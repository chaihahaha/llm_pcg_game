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
from .effects import MAX_REACH, EffectContext, apply_program, time_skip_claim
from .entities import normalize_inventory
from .genres import clean_world_text
from .llm import ToolsUnsupported, parse_json_loose
from .rng import hash_int
from .terrain import default_desc, is_solid, normalize_kind, symbol_of
from .toolbox import (ToolBox, ensure_toolbox, llm_supports_tools,
                      tools_for_task)

# Punctuation / whitespace are ignored when matching a learned action, so
# ``do 向下挖掘`` / ``do 向下挖掘！`` / ``do  "dig" `` all hit the same entry.
_NORM_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_POSITION_OPS = {"set_tile", "create_object", "move_object", "create_npc", "move_player", "event"}

# Code-side time table (raw hours before action_cost_multiplier).  Model
# supplied ``cost_hours`` may only clamp this downward, never inflate it.
OP_COST_HOURS = {
    "set_tile": 2,
    "create_object": 1,
    "move_object": 1,
    "destroy_object": 1,
    "create_npc": 1,
    "rule": 2,
    "hook": 2,
    "code": 3,
    "simrule": 1,
    "remove_simrule": 1,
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

        narr = clean_world_text(data.get("narrative") or "")
        if narr or not data.get("feasible"):
            data["narrative"] = narr or "你尝试了一下，但没有成功。"
        else:
            # a feasible action may intentionally carry its prose in an event
            # effect instead of the free-text narrative field.
            data["narrative"] = ""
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
        # Legacy JSON replies bypass ToolBox.action_to_program; apply the same
        # guard here so planning chatter can never reach the player or journal.
        narr = str(data.get("narrative") or "").strip()
        if narr and ToolBox._looks_like_meta_action_narrative(narr):
            data["narrative"] = ("你完成了这个动作。" if data.get("feasible")
                                 else "你尝试了一下，但没有成功。")
        narr = str(data.get("narrative") or "").strip()
        if narr and time_skip_claim(narr):
            # Final guard for legacy/no-retry paths: the engine never jumps
            # years in one action, so never print or persist that claim.
            data["narrative"] = ("你试着做了想做的事，但时间照常流逝，并没有跳到多年以后。"
                                 if data.get("feasible") else "你尝试了一下，但没有成功。")
        patches = data.get("patches")
        patch_list = []
        if isinstance(patches, list):
            for p in patches:
                if isinstance(p, dict) and p and p not in patch_list:
                    patch_list.append(p)
        single = data.get("patch")
        if isinstance(single, dict) and single and single not in patch_list:
            patch_list.append(single)
        if patch_list:
            data["patches"] = patch_list
            data["patch"] = patch_list[0]
        elif "patch" in data and data.get("patch"):
            data.pop("patch", None)
        # World-rule patches are executed by Game._do_freeform, which composes
        # the player-facing narrative from the real _apply_patch results.  No
        # regex or word list tries to judge whether model prose contradicts
        # them here; a patch-bearing action never trusts its prose outcome.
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
        try:
            zone = self.wm.ensure_node(2, player.x, player.y)
            chunk = self.wm.ensure_node(3, player.x, player.y)
            if chunk:
                label = (f"{zone.get('name', '')}·{chunk.get('name', '')}"
                         if zone else str(chunk.get("name") or ""))
                if label.strip("·"):
                    lines.append(f"所在地：{label}")
        except Exception:  # noqa: BLE001 - label is advisory context only
            pass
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
                note = ""
                tname = str(t.get("name") or "").strip()
                if tname:
                    note += f"「{tname[:12]}」"
                if is_solid(t.get("terrain") or ""):
                    note += "(阻挡通行)"
                tag = f"{dx:+d},{dy:+d}:{symbol_of(t['terrain'])}{note}"
                o = self.store.objects_at(wid, player.x + dx, player.y + dy)
                n = self.store.npcs_at(wid, player.x + dx, player.y + dy)
                if o:
                    tag += f"[{o[0]['name']}]"
                if n:
                    tag += f"[{n[0]['name']}]"
                around.append(tag)
        lines.append("相邻：" + " ".join(around))

        # Nearest blocking tile along each cardinal direction within reach.
        # A model told to "clear the barricade blocking the middle wall" kept
        # painting an unrelated neighbour tile because it could not see that
        # the real wall (with the named object) was one/two cells further on.
        blockers = []
        for label, bx, by in (("北", 0, -1), ("南", 0, 1),
                              ("西", -1, 0), ("东", 1, 0)):
            for step in range(1, MAX_REACH + 1):
                x, y = player.x + bx * step, player.y + by * step
                t = self.store.get_tile(wid, x, y)
                if not t:
                    break
                if is_solid(t.get("terrain") or ""):
                    tname = str(t.get("name") or "").strip() or default_desc(t["terrain"])
                    objs_block = self.store.objects_at(wid, x, y)
                    extra = ("[" + "、".join(str(o["name"]) for o in objs_block) + "]"
                             if objs_block else "")
                    blockers.append(f"正{label}{step}格({x},{y}){tname}"
                                    f"（{t['terrain']}，阻挡通行）{extra}")
                    break
        if blockers:
            lines.append("阻挡方向：" + "；".join(blockers))

        objs2 = self.store.objects_near(wid, player.x, player.y, MAX_REACH, limit=8)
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

    def replayable_actions(self) -> List[dict]:
        """Stored actions that are safe to replay without another LLM call."""
        out = []
        for action in self.store.list_actions(self.wm.world_id):
            spec = action.get("spec") or {}
            if self._is_unrepeatable(spec.get("effects") or []):
                continue
            out.append(action)
        return out

    def learned_digest(self) -> str:
        rows = self.replayable_actions()
        if not rows:
            return ""
        return "；".join(f"{a['name']}（{a['title']}）" for a in rows[:12])

    # --------------------------------------------------------------- resolve
    def _has_world_change(self, program: Any) -> bool:
        """True if a program contains more than pure event/prose narration."""
        if not isinstance(program, dict):
            return False
        effects = program.get("effects")
        if isinstance(effects, list):
            for eff in effects:
                if isinstance(eff, dict) and str(eff.get("op") or "").strip() not in ("", "event"):
                    return True
        if program.get("new_action"):
            return True
        patches = program.get("patches")
        if isinstance(patches, list) and any(isinstance(p, dict) and p for p in patches):
            return True
        return bool(isinstance(program.get("patch"), dict) and program.get("patch"))

    @staticmethod
    def _effect_merge_key(eff: Dict[str, Any]) -> Tuple:
        """Semantic identity used to merge a retry with accepted round-one effects."""
        op = str(eff.get("op") or "").strip()
        if op in ("update_object", "destroy_object", "move_object"):
            return (op, str(eff.get("id")))
        if op == "set_tile":
            return (op, eff.get("x"), eff.get("y"))
        if op == "create_object":
            return (op, eff.get("x"), eff.get("y"), str(eff.get("name") or ""))
        if op == "create_npc":
            return (op, str(eff.get("name") or ""))
        if op == "set_npc":
            return (op, str(eff.get("name") or eff.get("npc") or ""))
        if op == "grant":
            try:
                qty = int(eff.get("qty", 1) or 1)
            except (TypeError, ValueError, OverflowError):
                qty = 1
            return (op, str(eff.get("item") or ""), qty)
        if op == "relation":
            return (op, str(eff.get("a_kind") or ""), str(eff.get("a_name") or ""),
                    str(eff.get("b_kind") or ""), str(eff.get("b_name") or ""),
                    str(eff.get("kind") or ""))
        if op == "memory":
            return (op, str(eff.get("npc") or eff.get("name") or ""),
                    str(eff.get("text") or ""))
        if op == "move_player":
            return (op, eff.get("x"), eff.get("y"), eff.get("dx"), eff.get("dy"))
        if op in ("damage_player", "heal_player"):
            return (op, eff.get("amount"))
        if op in ("damage_npc", "heal_npc"):
            return (op, str(eff.get("npc") or eff.get("name") or ""), eff.get("amount"))
        if op == "event":
            return (op, str(eff.get("text") or ""))
        return (op, tuple(sorted((str(k), repr(v)) for k, v in eff.items()
                                if k not in ("reason", "note"))))

    @classmethod
    def _merge_retry_program(cls, first: Dict[str, Any],
                             second: Dict[str, Any]) -> Dict[str, Any]:
        """Keep accepted round-one effects when the retry only returns a subset.

        Live torch-gift test: the first action response had a valid grant plus
        set_npc/relation, but the prose contained an English word.  The retry
        rewrote the prose cleanly while re-emitting only the grant, silently
        dropping the NPC memory/relation update.  Use the retry's corrections
        and narrative, but restore accepted effects it forgot to repeat.
        """
        if not isinstance(first, dict):
            return second if isinstance(second, dict) else {}
        if not isinstance(second, dict):
            return first
        out = dict(second)
        first_eff = [e for e in (first.get("effects") or []) if isinstance(e, dict)]
        second_eff = [e for e in (second.get("effects") or []) if isinstance(e, dict)]
        second_by_key = {cls._effect_merge_key(e): e for e in second_eff}
        merged_eff: List[dict] = []
        first_keys = set()
        for eff in first_eff:
            key = cls._effect_merge_key(eff)
            first_keys.add(key)
            if key in second_by_key:
                repl = dict(second_by_key[key])
                # A negative grant loses its inferred recipient when the retry
                # omits the sibling set_npc; carry it over.
                if (str(repl.get("op") or "") == "grant"
                        and not str(repl.get("npc") or repl.get("name") or "").strip()):
                    target = str(eff.get("npc") or eff.get("name") or "").strip()
                    if target:
                        repl["npc"] = target
                merged_eff.append(repl)
            else:
                merged_eff.append(dict(eff))
        for eff in second_eff:
            if cls._effect_merge_key(eff) not in first_keys:
                merged_eff.append(dict(eff))
        out["effects"] = merged_eff

        def patch_key(item: Dict[str, Any]) -> Tuple:
            return (str(item.get("kind") or ""), str(item.get("key") or ""),
                    str(item.get("hook") or ""), str(item.get("source") or ""),
                    str(item.get("name") or ""), str(item.get("trigger") or ""))

        first_patch_list = first.get("patches") if isinstance(first.get("patches"), list) else (
            [first["patch"]] if isinstance(first.get("patch"), dict) and first.get("patch") else [])
        second_patch_list = second.get("patches") if isinstance(second.get("patches"), list) else (
            [second["patch"]] if isinstance(second.get("patch"), dict) and second.get("patch") else [])
        if first_patch_list:
            merged_patches = [dict(p) for p in second_patch_list if isinstance(p, dict)]
            seen = {patch_key(p) for p in merged_patches}
            # Accepted round-one tool calls are engine-validated work.  Restore
            # any patch the retry forgot to repeat; Game builds the narrative
            # from actual execution results, so retry prose can never contradict
            # whether those patches really took effect.
            for p in first_patch_list:
                if not isinstance(p, dict):
                    continue
                if patch_key(p) not in seen:
                    merged_patches.append(dict(p))
                    seen.add(patch_key(p))
            out["patches"] = merged_patches
            if merged_patches:
                out["patch"] = merged_patches[0]
        if not out.get("new_action") and first.get("new_action"):
            out["new_action"] = first["new_action"]
            if first.get("action"):
                out["action"] = first["action"]
        if out.get("cost_hours") is None and first.get("cost_hours") is not None:
            out["cost_hours"] = first["cost_hours"]
        merged_patches = out.get("patches") if isinstance(out.get("patches"), list) else []
        new_action = out.get("new_action")
        feasible = bool(merged_eff or merged_patches or new_action)
        out["feasible"] = feasible
        narr = str(out.get("narrative") or "").strip()
        if feasible and (not narr or narr == "你尝试了一下，但没有成功。"):
            out["narrative"] = ToolBox._fallback_action_narrative(
                merged_eff, merged_patches, new_action)
            out["narrative_auto"] = True
        return out

    def resolve(self, player, text: str, feedback: str = "") -> Dict[str, Any]:
        seed = hash_int("action", self.wm.world_id, player.x, player.y, text,
                        mod=2 ** 31)
        scene = self.scene(player)
        quest = None
        if self.narrator is not None:
            try:
                quest = self.narrator.current_quest()
            except Exception:  # noqa: BLE001 - quest context is best-effort
                quest = None
        if quest:
            qd = quest.get("data") or {}
            scene += (f"\n当前任务：「{quest.get('title', '')}」"
                      f"目标：{str(qd.get('objective') or '')[:80]}")
        msg = prompts.action_task(
            seed, text,
            f"{player.data['name']} Lv{player.data['level']} HP{player.hp}/"
            f"{player.data['hp_max']} 金币{player.data['gold']}",
            scene, self.inventory(player),
            self.wm.world_bible(),
            self.rules.rules_digest(), self.rules.hooks_doc(), prompts.EFFECT_OPS_DOC,
            prompts.RULE_DOC, self.learned_digest(),
            int(cfg_get(self.cfg, "actions.max_hours", 24)),
        )
        if feedback:
            msg += ("\n【上一次动作执行失败】" + str(feedback)[:400] + "\n"
                    "程序已经执行但被世界规则挡下，没有生效。请根据这个真实结果修正 effects："
                    "目标物体挡住去路时不要用 move_player 撞上去；若那一格的地形本身是 "
                    "mountain、cave 等实心地形，只 update_object(solid:false) 不会让路可走，"
                    "必须同时用 set_tile 把同一坐标改成 road、ruins、hill、grass 等可通行地形"
                    "（也可同时 update_object/destroy_object 清理物体），或改为相邻可通行格。"
                    "重试时叙事正文仍须是第二人称的最终结果画面，不要写「玩家在…」「修正方案」"
                    "或坐标偏移等分析过程。\n")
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
                        program2 = tb.action_to_program(resp2, player)[0]
                        # A retry that drops already-valid effects (e.g. keeps
                        # only the grant and forgets set_npc/relation after a
                        # prose-only rejection) must not erase them.  Merge so
                        # the corrected narrative/calls win while valid
                        # round-one effects are restored.
                        program = self._merge_retry_program(program, program2)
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
                    if kind in ("rule", "hook", "code", "simrule", "remove_simrule"):
                        total += int(OP_COST_HOURS.get(kind, 0))
        else:
            patch = program.get("patch")
            if isinstance(patch, dict) and patch:
                kind = str(patch.get("kind") or "").strip()
                if kind in ("rule", "hook", "code", "simrule", "remove_simrule"):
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

    @staticmethod
    def _is_loot_grant(effects: List[dict]) -> bool:
        """True for actions that mint items without consuming anything.

        Replaying such a learned action with ``do <name>`` used to hand out
        the same salt brick / ore forever with zero time and zero LLM cost.
        Trades (positive + negative grant) and utility actions are fine.
        """
        has_positive = False
        has_negative = False
        for eff in effects or []:
            if not isinstance(eff, dict) or str(eff.get("op") or "") != "grant":
                continue
            try:
                qty = int(eff.get("qty", 1) if eff.get("qty") is not None else 1)
            except (TypeError, ValueError, OverflowError):
                qty = 1
            if qty < 0:
                has_negative = True
            elif qty > 0:
                has_positive = True
        return has_positive and not has_negative

    @classmethod
    def _is_unrepeatable(cls, effects: List[dict]) -> bool:
        """Stored actions that must never become free, repeatable effects.

        Besides one-way loot grants, replaying an action that spawns living
        beings (``create_npc`` or ``create_object`` with kind ``creature``)
        would let the player summon unlimited sheep or people at will.
        """
        if cls._is_loot_grant(effects):
            return True
        for eff in effects or []:
            if not isinstance(eff, dict):
                continue
            op = str(eff.get("op") or "").strip()
            if op == "create_npc":
                return True
            if op == "create_object":
                kind = normalize_kind(str(eff.get("kind") or "object"))
                if kind == "creature":
                    return True
        return False

    def _learned_targets_nearby(self, effects: List[dict], player: Any) -> bool:
        """True when every named NPC touched by a stored action is within reach.

        A learned trade like ``barter`` hard-codes 何婶; replaying it on the
        other side of the map must not remotely change her mood or hand out
        goods.  When the target is not nearby the caller falls back to a fresh
        LLM resolution in the current scene.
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
        if px is None:
            return True
        for eff in effects or []:
            if not isinstance(eff, dict):
                continue
            if str(eff.get("op") or "").strip() not in (
                    "set_npc", "damage_npc", "heal_npc", "memory"):
                continue
            name = str(eff.get("name") or eff.get("npc") or "").strip()
            if not name:
                continue
            npc = self.store.find_npc_by_name(self.wm.world_id, name)
            if not npc:
                return False
            dist = max(abs(int(npc["x"]) - px), abs(int(npc["y"]) - py))
            if dist > MAX_REACH:
                return False
        return True

    def learn(self, spec: Dict[str, Any], tick: int = 0, player: Any = None) -> Tuple[bool, str]:
        name = str(spec.get("name") or spec.get("action") or "").strip()[:24]
        if not name:
            return False, ""
        title = str(spec.get("title") or name)[:40]
        description = str(spec.get("description") or spec.get("narrative") or "")[:200]
        effects = self._normalize_effects(spec.get("effects"), player)
        if not effects:
            return False, ""
        if self._is_unrepeatable(effects):
            # One-off finds and summoned creatures stay one-off; they must not
            # become free vending machines or summoning circles.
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
                effects = spec.get("effects") or []
                if self._is_unrepeatable(effects):
                    continue
                if not self._learned_targets_nearby(effects, player):
                    continue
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
