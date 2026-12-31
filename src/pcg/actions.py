"""Free-form actions: "我想向下挖进入地底" / "砍这棵树".

The player types whatever they want; the model turns it into an *action
program* — a small list of whitelisted effects, optionally plus a runtime patch
when the action implies changing how the game works.  Programs that look
re-useful are stored as named actions, so the same verb works forever after
without another round-trip.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from . import prompts
from .config import cfg_get
from .effects import EffectContext, apply_program
from .entities import normalize_inventory
from .genres import clean_world_text
from .llm import ToolsUnsupported, parse_json_loose
from .rng import hash_int
from .terrain import default_desc, symbol_of
from .toolbox import ensure_toolbox, llm_supports_tools, tools_for_task

# Punctuation / whitespace are ignored when matching a learned action, so
# ``do 向下挖掘`` / ``do 向下挖掘！`` / ``do  "dig" `` all hit the same entry.
_NORM_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_POSITION_OPS = {"set_tile", "create_object", "create_npc", "move_player", "event"}

# Code-side time table (raw hours before action_cost_multiplier).  Model
# supplied ``cost_hours`` may only clamp this downward, never inflate it.
OP_COST_HOURS = {
    "set_tile": 2,
    "create_object": 1,
    "destroy_object": 1,
    "create_npc": 1,
    "rule": 2,
    "hook": 2,
    "code": 3,
}


def _norm_action_text(text: Any) -> str:
    return _NORM_RE.sub("", str(text or "").lower())


def _model_hours(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num) or num < 0:
        return None
    return int(round(num))


class ActionResolver:
    def __init__(self, store, llm, cfg: Dict[str, Any], wm, rules, narrator=None, logger=None):
        self.store = store
        self.llm = llm
        self.cfg = cfg
        self.wm = wm
        self.rules = rules
        self.narrator = narrator
        self.logger = logger
        self.toolbox = None

    def _toolbox(self):
        return ensure_toolbox(self, store=self.store, wm=self.wm, rules=self.rules,
                              actions=self, evolution=None, narrator=self.narrator)

    @staticmethod
    def _from_json_content(content: str) -> Optional[dict]:
        text = str(content or "").strip()
        if not text or not text.startswith("{"):
            return None
        try:
            parsed = parse_json_loose(text)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(parsed, dict) and any(
                k in parsed for k in ("feasible", "effects", "narrative", "patch")):
            return parsed
        return None

    # Natural-language keys inside action programs.  Technical keys (terrain,
    # kind, op, key, value, source, hook, expr, register_action.name) stay as-is.
    _TEXT_KEYS = ("name", "desc", "detail", "text", "item", "about", "note", "reason",
                  "status", "mood", "race", "role", "personality", "appearance",
                  "title", "description")

    @classmethod
    def _clean_program_text(cls, data: dict) -> None:
        def clean_obj(obj: Any, keys: tuple) -> None:
            if not isinstance(obj, dict):
                return
            for key in keys:
                if isinstance(obj.get(key), str):
                    obj[key] = clean_world_text(obj[key])

        data["narrative"] = (clean_world_text(data.get("narrative") or "")
                             or "你尝试了一下，但没有成功。")
        effects = data.get("effects")
        if isinstance(effects, list):
            for eff in effects:
                clean_obj(eff, cls._TEXT_KEYS)
        patches = data.get("patches")
        if isinstance(patches, list):
            for patch in patches:
                clean_obj(patch, ("reason", "name"))
        clean_obj(data.get("patch"), ("reason", "name"))
        new_action = data.get("new_action")
        if isinstance(new_action, dict):
            clean_obj(new_action, ("title", "description"))
            if isinstance(new_action.get("effects"), list):
                for eff in new_action["effects"]:
                    clean_obj(eff, cls._TEXT_KEYS)

    @classmethod
    def _normalize_action(cls, data: Any) -> Dict[str, Any]:
        if not isinstance(data, dict):
            data = {}
        data.setdefault("feasible", False)
        data.setdefault("narrative", "你尝试了一下，但没有成功。")
        cls._clean_program_text(data)
        return data

    # ------------------------------------------------------------------ view
    def scene(self, player) -> str:
        wid = self.wm.world_id
        tile = self.wm.tile_at(player.x, player.y)
        lines = [
            f"你站在 ({player.x},{player.y})：{tile.get('name') or default_desc(tile['terrain'])}"
            f"（{tile['terrain']}）{(tile.get('desc') or '')[:50]}",
        ]
        objs = self.store.objects_at(wid, player.x, player.y)
        if objs:
            lines.append("脚下物体：" + "；".join(f"{o['name']}({o['kind']})" for o in objs))
        npcs = self.store.npcs_at(wid, player.x, player.y)
        if npcs:
            lines.append("脚下人物：" + "；".join(f"{n['name']}({n['role']})" for n in npcs))

        around = []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            t = self.store.get_tile(wid, player.x + dx, player.y + dy)
            if t:
                tag = f"{dx:+d},{dy:+d}:{symbol_of(t['terrain'])}"
                o = self.store.objects_at(wid, player.x + dx, player.y + dy)
                n = self.store.npcs_at(wid, player.x + dx, player.y + dy)
                if o:
                    tag += f"[{o[0]['name']}]"
                if n:
                    tag += f"[{n[0]['name']}]"
                around.append(tag)
        lines.append("相邻：" + " ".join(around))

        objs2 = self.store.objects_near(wid, player.x, player.y, 4, limit=8)
        if objs2:
            lines.append("附近物体：" + "；".join(
                f"#{o['id']}{o['name']}({o['kind']})[{o['x']},{o['y']}]" for o in objs2))
        npcs2 = self.store.npcs_near(wid, player.x, player.y, 5, limit=6)
        if npcs2:
            lines.append("附近人物：" + "；".join(
                f"{n['name']}({n['role']},{n['mood']})[{n['x']},{n['y']}]" for n in npcs2))
        events = self.store.events_for_player(wid, player.x, player.y, 32, limit=5)
        if events:
            lines.append("近来此地：" + "；".join(e["summary"][:50] for e in events))
        return "\n".join(lines)

    def inventory(self, player) -> str:
        state = player.data.get("state")
        inv = normalize_inventory(state.get("inventory") if isinstance(state, dict) else None)
        return "、".join(f"{k}x{v}" for k, v in inv.items()) if inv else "（空）"

    def learned_digest(self) -> str:
        rows = self.store.list_actions(self.wm.world_id)
        if not rows:
            return ""
        return "；".join(f"{a['name']}（{a['title']}）" for a in rows[:12])

    # --------------------------------------------------------------- resolve
    def resolve(self, player, text: str) -> Dict[str, Any]:
        seed = hash_int("action", self.wm.world_id, player.x, player.y, text,
                        mod=2 ** 31)
        msg = prompts.action_task(
            seed, text,
            f"{player.data['name']} Lv{player.data['level']} HP{player.hp}/"
            f"{player.data['hp_max']} 金币{player.data['gold']}",
            self.scene(player), self.inventory(player),
            self.wm.world_bible(),
            self.rules.rules_digest(), self.rules.hooks_doc(), prompts.EFFECT_OPS_DOC,
            prompts.RULE_DOC, self.learned_digest(),
            int(cfg_get(self.cfg, "actions.max_hours", 24)),
        )
        msgs = prompts.build(self.wm.world_bible(), msg)
        if llm_supports_tools(self.llm):
            tb = self._toolbox()
            tools = tools_for_task("action")
            try:
                resp = self.llm.chat_tools(msgs, tools, task="action",
                                           max_tokens=1100, temperature=0.6)
                if not resp.get("tool_calls"):
                    parsed = self._from_json_content(resp.get("content"))
                    if parsed is not None:
                        return self._normalize_action(parsed)
                    return self._normalize_action(tb.action_to_program(resp, player)[0])
                program, errors = tb.action_to_program(resp, player)
                if errors:
                    fb = tb.feedback_messages(msgs, resp, errors)
                    resp2 = self.llm.chat_tools(fb, tools, task="action",
                                                max_tokens=1100, temperature=0.6)
                    if resp2.get("tool_calls") or str(resp2.get("content") or "").strip():
                        program = tb.action_to_program(resp2, player)[0]
                return self._normalize_action(program)
            except ToolsUnsupported:
                pass
        fb_msgs = prompts.build(self.wm.world_bible(),
                                msg + prompts.legacy_hint("action"))
        data = self.llm.json(fb_msgs, task="action", max_tokens=1100, temperature=0.6,
                             default={})
        return self._normalize_action(data)

    def apply(self, player, program: Dict[str, Any]) -> List[str]:
        ctx = EffectContext(self.store, self.wm.world_id, self.wm, self.rules, player,
                            tick=self.store.get_world_tick(self.wm.world_id),
                            narrator=self.narrator, actions=self, logger=self.logger)
        return apply_program(ctx, program)

    # ------------------------------------------------------------ action costs
    def _estimate_effect_hours(self, effects: Any) -> int:
        total = 0
        if isinstance(effects, list):
            for eff in effects:
                if isinstance(eff, dict):
                    total += int(OP_COST_HOURS.get(str(eff.get("op") or "").strip(), 0))
        return total

    def estimate_hours(self, program: Dict[str, Any]) -> int:
        """Raw hours implied by the effect table (+ patch kind)."""
        if not isinstance(program, dict):
            return 0
        total = self._estimate_effect_hours(program.get("effects"))
        patches = program.get("patches")
        if isinstance(patches, list):
            for patch in patches:
                if isinstance(patch, dict) and patch:
                    kind = str(patch.get("kind") or "").strip()
                    if kind in ("rule", "hook", "code"):
                        total += int(OP_COST_HOURS.get(kind, 0))
        else:
            patch = program.get("patch")
            if isinstance(patch, dict) and patch:
                kind = str(patch.get("kind") or "").strip()
                if kind in ("rule", "hook", "code"):
                    total += int(OP_COST_HOURS.get(kind, 0))
        return total

    def program_cost(self, program: Dict[str, Any]) -> int:
        """Code-computed 'do' duration.

        The model's ``cost_hours`` is only trusted as a downward clamp: an
        action that rewrites terrain cannot become instant because the model
        wrote 0.5, while a model that asks for 9 hours on a cheap op is capped
        by the op table.
        """
        if not isinstance(program, dict):
            return 0
        base = max(0, int(self.estimate_hours(program)))
        model_raw = _model_hours(program.get("cost_hours"))
        if model_raw is not None and base > 0:
            # downward clamp only.  Physical/terrain effects must never become
            # instantaneous because the model wrote 0 or 0.5; pure rule/code
            # patches may still be declared free.
            floor = 1 if self._estimate_effect_hours(program.get("effects")) > 0 else 0
            base = min(base, max(floor, model_raw))
        cap = int(cfg_get(self.cfg, "actions.max_hours", 24))
        hours = max(0, min(cap, base))
        try:
            mult = float(self.rules.get("action_cost_multiplier", 1.0))
        except (TypeError, ValueError, OverflowError):
            mult = 1.0
        return int(round(hours * mult))

    # ----------------------------------------------------------- learned actions
    def _normalize_effects(self, effects: Any, player: Any) -> List[dict]:
        """Store action positions relative to the player (dx/dy only).

        Absolute x/y baked into a learned action would replay at the old spot
        forever.  Convert them once, at learn time; replay resolves dx/dy
        against wherever the player stands now, with the usual reach check.
        """
        px = py = None
        if player is not None:
            if isinstance(player, dict):
                try:
                    px, py = int(player.get("x", 0)), int(player.get("y", 0))
                except (TypeError, ValueError, OverflowError):
                    px = py = None
            else:
                try:
                    px, py = int(player.x), int(player.y)
                except (AttributeError, TypeError, ValueError):
                    px = py = None
        if px is None:
            row = self.store.get_player(self.wm.world_id)
            if row:
                px, py = int(row.get("x", 0)), int(row.get("y", 0))
        out: List[dict] = []
        if not isinstance(effects, list):
            return out
        for raw in effects:
            if not isinstance(raw, dict):
                continue
            eff = dict(raw)
            if str(eff.get("op") or "").strip() in _POSITION_OPS:
                if eff.get("x") is not None or eff.get("y") is not None:
                    if px is not None:
                        try:
                            x = int(eff.get("x", px))
                            y = int(eff.get("y", py))
                            eff["dx"] = x - px
                            eff["dy"] = y - py
                        except (TypeError, ValueError, OverflowError):
                            pass
                    eff.pop("x", None)
                    eff.pop("y", None)
            out.append(eff)
        return out

    def learn(self, spec: Dict[str, Any], tick: int = 0, player: Any = None) -> Tuple[bool, str]:
        name = str(spec.get("name") or spec.get("action") or "").strip()[:24]
        if not name:
            return False, ""
        title = str(spec.get("title") or name)[:40]
        description = str(spec.get("description") or spec.get("narrative") or "")[:200]
        effects = self._normalize_effects(spec.get("effects"), player)
        if not effects:
            return False, ""
        code_hours = self._estimate_effect_hours(effects)
        model_raw = _model_hours(spec.get("cost_hours"))
        if model_raw is not None and code_hours > 0:
            code_hours = min(code_hours, max(1, model_raw))
        payload = {
            "effects": effects,
            "cost_hours": max(0, int(code_hours)),
            "narrative": str(spec.get("narrative") or "")[:200],
        }
        self.store.upsert_action(self.wm.world_id, name, title, description, payload, tick=tick)
        self.store.commit()
        return True, title or name

    def try_learned(self, text: str, player) -> Optional[Tuple[dict, dict]]:
        """Replay a stored action only for an exact ``do <name|title>`` match.

        Substring matching used to fire on ordinary sentences ("我随手 dig 了
        一下…"); now punctuation/whitespace are normalised and the whole phrase
        must equal the action's name or title.
        """
        needle = _norm_action_text(text)
        if not needle:
            return None
        for action in self.store.list_actions(self.wm.world_id):
            keys = [_norm_action_text(action["name"]), _norm_action_text(action["title"])]
            if any(k and needle == k for k in keys):
                spec = action.get("spec") or {}
                program = {
                    "feasible": True,
                    "narrative": spec.get("narrative") or f"你再次{action['title']}。",
                    "cost_hours": spec.get("cost_hours", 0),
                    "effects": spec.get("effects") or [],
                    "action": action["name"],
                    "replayed": True,
                }
                return program, action
        return None
