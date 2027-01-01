"""Game orchestration + text REPL.

The player never sees the whole world: they see a 16x16 window, and can
"click" a tile by inspecting it.  Exploration drives time forward, time drives
multi-LOD evolution, and evolution writes back to SQLite.
"""
from __future__ import annotations

import logging
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import entities, render
from .actions import ActionResolver
from .config import cfg_get
from .db import CacheStore, Store
from .effects import EffectContext, apply_program, is_failure_line, time_skip_claim
from .evolution import EvolutionEngine
from .llm import LLMClient
from .narrative import Narrator
from .rng import hash_int
from .rules import RuntimeRules
from .sim import sim_state
from .tokens import sanitize_text
from .world import LOD_CHUNK, WorldManager

_DIRS = ["w", "a", "s", "d", "n", "e", "s", "w"]

# a single terminal line never needs more than this; keeps prompts/outputs sane
MAX_COMMAND_CHARS = 1000

# commands that make sense while unconscious
_PASSIVE_COMMANDS = {"look", "l", "stats", "journal", "story", "world", "help", "h", "?",
                     "rules", "patches", "laws", "actions", "acts", "inspect", "i", "x",
                     "quit", "exit", "q"}


def _setup_logger(verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger("pcg")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    if verbose:
        logger.setLevel(logging.INFO)
    elif logger.level == logging.NOTSET:
        logger.setLevel(logging.WARNING)
    return logger


class Game:
    def __init__(self, cfg: Dict[str, Any], logger=None, verbose: bool = False):
        self.cfg = cfg
        self.logger = logger or _setup_logger(verbose)
        db_path = str(cfg_get(cfg, "game.db_path", "data/world.db"))
        self.store = Store(db_path)
        cache_path = str(cfg_get(cfg, "llm.cache_path", "data/llm_cache.db"))
        self.cache = CacheStore(cache_path)
        self.llm = LLMClient(cfg, store=self.cache, logger=self.logger)
        self.wm = WorldManager(self.store, self.llm, cfg, logger=self.logger)
        self.narrator: Optional[Narrator] = None
        self.evolution: Optional[EvolutionEngine] = None
        self.player: Optional[entities.Player] = None
        self.world_id: Optional[int] = None
        self.view_size = int(cfg_get(cfg, "world.view_size", 16))
        self.auto_story = True

    # -------------------------------------------------------------- lifecycle
    def new_world(self, seed: Optional[int] = None, hint: str = "",
                  genre: Optional[str] = None) -> Dict[str, Any]:
        world = self.wm.create(seed=seed, hint=hint, genre=genre)
        self.world_id = self.wm.world_id
        self.store.set_world_tick(self.world_id, 0)
        sx = int(cfg_get(self.cfg, "world.start_x", 8))
        sy = int(cfg_get(self.cfg, "world.start_y", 8))
        self.wm.ensure_area(sx - 2, sy - 2, sx + 2, sy + 2)
        sx, sy = self.wm.find_spawn(sx, sy)
        self.store.create_player(
            self.world_id, "旅人", sx, sy,
            int(cfg_get(self.cfg, "game.player_hp", 30)),
            int(cfg_get(self.cfg, "game.player_atk", 5)),
            int(cfg_get(self.cfg, "game.player_def", 2)),
        )
        self._wire()
        half = self.view_size // 2
        self.wm.ensure_area(sx - half, sy - half, sx - half + self.view_size - 1,
                            sy - half + self.view_size - 1)
        self.store.commit()
        if self.auto_story and self.player:
            self.narrator.maybe_new_story(self.player)
        return world

    def load_world(self, world_id: Optional[int] = None) -> Dict[str, Any]:
        if world_id is None:
            row = self.store.conn.execute("SELECT id FROM worlds ORDER BY id DESC LIMIT 1").fetchone()
            if not row:
                raise ValueError("数据库里没有世界，请先 --new")
            world_id = int(row["id"])
        world = self.wm.load(world_id)
        self.world_id = world_id
        self._wire()
        if self.player is None:
            raise ValueError("这个世界还没有玩家数据")
        # Repair valleys sealed across chunk borders by older worldgen code.
        carved = self.wm.repair_passable_connectivity((self.player.x, self.player.y))
        if carved and self.logger:
            self.logger.warning("world connectivity repaired on load: carved %d tile(s)", carved)
        return world

    def check_backend_matches(self) -> None:
        """Refuse to edit a save authored by a different backend.

        Mock and real models produce structurally identical but semantically
        different content, so letting them write to the same save silently
        replaces real prose with fabricated prose.
        """
        if cfg_get(self.cfg, "game.allow_mixed_backend", False):
            return
        world = self.store.get_world(self.world_id)
        saved = str((world.get("data") or {}).get("backend", "") or "")
        current = self.llm.backend_name
        if saved and saved != current:
            raise ValueError(
                f"存档由 {saved} 后端生成，当前是 {current} 后端。"
                f"混用会把已有内容覆盖为另一种来源的文本。\n"
                f"如确要如此，请加 --allow-mixed（或配置 game.allow_mixed_backend=true）。"
            )

    def _wire(self) -> None:
        self.world_id = self.wm.world_id
        self.rules = RuntimeRules(self.store, self.world_id, self.logger)
        self.narrator = Narrator(self.store, self.llm, self.cfg, self.wm, self.logger,
                                 rules=self.rules)
        self.actions = ActionResolver(self.store, self.llm, self.cfg, self.wm, self.rules,
                                      narrator=self.narrator, logger=self.logger)
        self.evolution = EvolutionEngine(self.store, self.llm, self.cfg, self.wm, self.logger,
                                         rules=self.rules)
        from .toolbox import ToolBox
        self.toolbox = ToolBox(self.store, self.wm, self.rules, actions=self.actions,
                               evolution=self.evolution, narrator=self.narrator,
                               logger=self.logger)
        self.narrator.toolbox = self.toolbox
        self.actions.toolbox = self.toolbox
        self.evolution.toolbox = self.toolbox
        self.player = entities.Player(self.store, self.world_id, rules=self.rules)
        self._bind_patch_api()
        self.rules.run_code_patches()

    def _bind_patch_api(self) -> None:
        """The surface a model-authored patch may monkey-patch."""
        world = self.store.get_world(self.world_id) or {}
        player = self.store.get_player(self.world_id) or {}
        api = {
            "world": {"name": world.get("name", ""), "era": world.get("era", ""),
                      "nations": [n["name"] for n in self.store.list_nations(self.world_id)][:8]},
            "player": {"name": player.get("name", ""), "x": player.get("x", 0),
                       "y": player.get("y", 0), "hp": player.get("hp", 0),
                       "level": player.get("level", 1)},
            "register_action": self._patch_register_action,
            "log": lambda msg: self.logger.info("[patch] %s", msg),
        }
        self.rules.bind_api(api)

    def _patch_register_action(self, spec) -> bool:
        if not isinstance(spec, dict):
            return False
        ok, _ = self.actions.learn(spec, tick=self.tick(), player=self.player)
        return ok

    def save(self) -> None:
        self.store.commit()

    def teleport(self, x: int, y: int) -> None:
        """Move the player without generating the intervening map.

        Used by tests/QA to exercise "walk far away, come back" without paying
        for dozens of chunk generations, and handy for debugging.
        """
        assert self.player is not None
        half = self.view_size // 2
        self.wm.ensure_area(x - half, y - half, x - half + self.view_size - 1,
                            y - half + self.view_size - 1)
        self.store.update_player(self.world_id, x=x, y=y, updated_tick=self.tick())
        self.player.refresh()
        self.wm.mark_explored(x, y)
        self.save()

    def close(self) -> None:
        try:
            self.store.commit()
            self.store.close()
        finally:
            self.cache.close()

    # ------------------------------------------------------------------- tick
    def tick(self) -> int:
        return int(self.store.get_world_tick(self.world_id))

    def weather(self) -> str:
        if not self.player:
            return ""
        chunk = self.wm.ensure_node(LOD_CHUNK, self.player.x, self.player.y)
        return str((chunk.get("data") or {}).get("weather", ""))

    # ---------------------------------------------------------------- display
    def draw(self) -> str:
        assert self.player is not None
        quest = self.narrator.current_quest()
        return render.render_status(self.player, self.tick(), self.weather(), quest, self.llm.stats)

    def look(self) -> str:
        assert self.player is not None
        return render.render_view(self.wm, self.player.x, self.player.y, self.view_size, self.player)

    # -------------------------------------------------------------- commands
    def execute(self, line: str) -> bool:
        # terminal input can carry lone surrogates (see tokens.sanitize_text);
        # clean at the single entry point so nothing downstream has to care
        line = sanitize_text(line or "").strip()
        if len(line) > MAX_COMMAND_CHARS:
            print(f"（输入过长，已截断到 {MAX_COMMAND_CHARS} 字）")
            line = line[:MAX_COMMAND_CHARS].strip()
        if not line:
            return True
        parts = line.split()
        cmd = parts[0].lower()
        rest = parts[1:]

        if cmd in ("quit", "exit", "q"):
            return False
        if self.player is not None and not self.player.alive and cmd not in _PASSIVE_COMMANDS:
            print("你已经倒下了，无法行动。输入 quit 退出，或查看 stats / journal。")
            return True
        if cmd in ("help", "h", "?"):
            print(render.render_help())
            return True
        if cmd in ("look", "l"):
            print(self.draw())
            print(self.look())
            return True
        if cmd in ("move", "go", "m"):
            if not rest:
                print("用法：move <方向>，例：move d")
                return True
            self._do_move(rest[0])
            return True
        if cmd in ("goto",):
            if len(rest) < 2:
                print("用法：goto <x> <y>")
                return True
            try:
                tx, ty = int(rest[0]), int(rest[1])
            except ValueError:
                print("坐标必须是整数。")
                return True
            self._do_goto(tx, ty)
            return True
        if cmd in ("inspect", "i", "x"):
            self._do_inspect(rest)
            return True
        if cmd in ("talk", "t"):
            self._do_talk(" ".join(rest))
            return True
        if cmd in ("attack", "a"):
            self._do_attack(" ".join(rest))
            return True
        if cmd in ("wait", "w8"):
            hours = 1
            if rest:
                try:
                    hours = max(1, min(720, int(rest[0])))
                except ValueError:
                    pass
            self._report_advance(hours, f"你原地等待了 {hours} 小时。", mode="world")
            print(self.draw())
            return True
        if cmd == "story":
            self._show_story()
            return True
        if cmd == "newstory":
            self.narrator.maybe_new_story(self.player, force=True)
            self._show_story()
            return True
        if cmd in ("complete", "finish"):
            self._do_complete(" ".join(rest))
            return True
        if cmd == "journal":
            n = 12
            if rest:
                try:
                    n = max(1, min(60, int(rest[0])))
                except ValueError:
                    pass
            self._show_journal(n)
            return True
        if cmd == "world":
            self._show_world()
            return True
        if cmd == "stats":
            self._show_stats()
            return True
        if cmd in ("do", "act", "try"):
            self._do_freeform(" ".join(rest), allow_replay=True)
            return True
        if cmd in ("actions", "acts"):
            self._show_actions()
            return True
        if cmd in ("rules", "patches", "laws"):
            self._show_rules()
            return True
        if cmd in ("legend", "图例", "symbols"):
            self._show_legend()
            return True
        if cmd == "auto":
            n = 10
            if rest:
                try:
                    n = max(1, min(200, int(rest[0])))
                except ValueError:
                    pass
            self._auto(n)
            return True
        # anything we do not recognise is treated as free-form intent, which is
        # the point: "挖开这里" should just work.  Learned actions are only
        # replayed by an explicit ``do <name|title>``, never by substring luck.
        self._do_freeform(line, allow_replay=False)
        return True

    # --------------------------------------------------------- free-form actions
    @staticmethod
    def _program_patches(program: Dict[str, Any]) -> List[dict]:
        out: List[dict] = []
        patches = program.get("patches")
        if isinstance(patches, list):
            for p in patches:
                if isinstance(p, dict) and p and p not in out:
                    out.append(p)
        single = program.get("patch")
        if isinstance(single, dict) and single and single not in out:
            out.append(single)
        return out

    @staticmethod
    def _without_model_events(program: Dict[str, Any]) -> Dict[str, Any]:
        """Patch-bearing actions are narrated by the engine, not by model events."""
        effects = program.get("effects")
        if not isinstance(effects, list):
            return program
        kept = [e for e in effects
                if not (isinstance(e, dict)
                        and str(e.get("op") or "").strip() == "event")]
        if len(kept) == len(effects):
            return program
        out = dict(program)
        out["effects"] = kept
        return out

    @staticmethod
    def _patch_outcome_narrative(applied: Optional[list],
                                 patch_results: List[Tuple[dict, bool, str]]) -> str:
        """Authoritative narrative built only from real execution results."""
        parts: List[str] = []
        for line in applied or []:
            text = str(line or "").strip()
            if text:
                parts.append(text)
        for _patch, ok, msg in patch_results:
            text = str(msg or "").strip()
            if not text:
                continue
            parts.append(text if ok else f"改写未能生效：{text}")
        if not parts:
            return "你尝试了一下，但没有成功。"
        text = "；".join(parts)
        if not text.endswith(("。", "！", "？")):
            text += "。"
        return text

    def _do_freeform(self, text: str, allow_replay: bool = True) -> None:
        assert self.player is not None
        text = (text or "").strip()
        if not text:
            print("用法：do <你想做的事>，例如：do 向下挖一条通往地底的竖井")
            return
        program, row = None, None
        replayed = self.actions.try_learned(text, self.player) if allow_replay else None
        if replayed:
            program, row = replayed
            self.store.bump_action_use(row["id"])
            self.store.commit()
            print(f"（复用已学会的动作「{row['title']}」）")
        else:
            print(f"  ⟳ 正在理解「{text}」…", flush=True)
            program = self.actions.resolve(self.player, text)

        if not program.get("feasible", False):
            print(program.get("narrative") or "你尝试了一下，但做不到。")
            return
        narrative = str(program.get("narrative") or "").strip()
        if self._program_patches(program):
            # The engine executes world-rule patches and owns their outcome:
            # drop model-authored event prose before it can enter history, and
            # replace the narrative with real _apply_patch results below.
            program = self._without_model_events(program)
        applied = self.actions.apply(self.player, program)
        # If every effect was blocked by the world (e.g. the model tried to
        # walk onto a solid object instead of clearing it), nothing changed:
        # feed the real execution error back once and let it revise.
        if (not replayed and applied
                and all(is_failure_line(line) for line in applied)):
            fb = "；".join(str(line).strip("（）") for line in applied)[:400]
            print("  ⟳ 动作受阻，正在换一种做法…", flush=True)
            program2 = self.actions.resolve(self.player, text, feedback=fb)
            if program2.get("feasible", False):
                if self._program_patches(program2):
                    program2 = self._without_model_events(program2)
                applied2 = self.actions.apply(self.player, program2)
                if (self._program_patches(program2)
                        or (applied2 and not all(is_failure_line(line)
                                                 for line in applied2))):
                    program, applied = program2, applied2
                    narrative = str(program.get("narrative") or "").strip()

        patches = self._program_patches(program)
        owned = bool(patches)
        if not owned and program.get("narrative_auto") and any(
                is_failure_line(line) for line in applied):
            if all(is_failure_line(line) for line in applied):
                narrative = "你尝试了一下，但没有成功。"
            else:
                narrative = "你试着做了想做的事，其中有些步骤没能如愿。"

        # Existing dynamic action rules see the world before any new rule
        # defined by this very action is installed, so a fresh rule cannot
        # fire on the action that created it.
        action_rule_lines: List[str] = []
        if not (applied and all(is_failure_line(line) for line in applied)):
            action_rule_lines = self._fire_dynamic_rules("action", intent=text)

        patch_results: List[Tuple[dict, bool, str]] = []
        for patch in patches:
            ok, msg = self._apply_patch(patch, reason=f"玩家动作：{text}", echo=False)
            patch_results.append((patch, ok, msg))
        if owned:
            narrative = self._patch_outcome_narrative(applied, patch_results)

        learned_line = ""
        new_action = program.get("new_action")
        if isinstance(new_action, dict) and new_action.get("effects"):
            ok, name = self.actions.learn(new_action, tick=self.tick(), player=self.player)
            if ok:
                learned_line = f"※ 学会新动作「{name}」，以后可直接 do {name}"

        patch_ok = any(ok for _p, ok, _msg in patch_results)
        changed = bool(
            applied and any(not is_failure_line(line) for line in applied)
        ) or patch_ok
        if not owned or changed:
            record_applied = applied
            if (owned and patch_ok and applied
                    and all(is_failure_line(line) for line in applied)):
                record_applied = []
            self._record_player_action(program, narrative, record_applied)

        if narrative:
            print(narrative)
        for line in applied:
            print("  ·", line)
        for line in action_rule_lines:
            print(line)
        for _patch, ok, msg in patch_results:
            print(f"※ {msg}" if ok else f"（世界法则改写失败：{msg}）")
        if learned_line:
            print(learned_line)

        hours = self.actions.program_cost(program)
        if hours > 0:
            self._report_advance(hours, f"（这个动作花了 {hours} 小时）", mode="local")
        print(self.draw())
        if self.player.alive:
            print(self.look())

    def _record_player_action(self, program: Dict[str, Any], narrative: str,
                              applied: Optional[list] = None) -> None:
        """Persist every successful free-form action into world history.

        Models often skip the explicit ``event`` effect, which left player
        deeds invisible to the journal, NPC history and evolution prompts —
        they are the *only* source of truth that the player already did
        something.  Skip only when the program already emitted its own event,
        and never log a turn where nothing actually changed (a lone
        set_cost_hours / rejected tool call, or an effect that failed).
        """
        assert self.player is not None
        narrative = str(narrative or "").strip()
        if narrative and time_skip_claim(narrative):
            narrative = "你试着做了一件事，但时间照常流逝，并没有跳到多年以后。"
        if not narrative or not isinstance(program, dict):
            return
        effects = program.get("effects")
        patches = program.get("patches")
        if not isinstance(patches, list) or not patches:
            patches = [program.get("patch")] if program.get("patch") else []
        has_effects = isinstance(effects, list) and bool(effects)
        if not (has_effects or patches or program.get("new_action")):
            return
        if applied and all(is_failure_line(line) for line in applied):
            return
        if isinstance(effects, list) and any(
                isinstance(e, dict) and str(e.get("op") or "").strip() == "event"
                for e in effects):
            return
        node_id = None
        try:
            chunk = self.wm.ensure_node(3, self.player.x, self.player.y)
            node_id = chunk.get("id") if chunk else None
        except Exception:  # noqa: BLE001 - history logging must not break a turn
            node_id = None
        self.store.add_event(self.world_id, self.tick(), 3, node_id,
                             self.player.x, self.player.y, "action", narrative[:200])
        self.store.commit()

    def _do_complete(self, note: str = "") -> None:
        assert self.player is not None
        note = (note or "").strip()[:160]
        node_id = None
        try:
            chunk = self.wm.ensure_node(3, self.player.x, self.player.y)
            node_id = chunk.get("id") if chunk else None
        except Exception:  # noqa: BLE001
            node_id = None
        title = self.narrator.complete_story(note=note, tick=self.tick(),
                                             x=self.player.x, y=self.player.y,
                                             node_id=node_id)
        if not title:
            print("当前没有进行中的任务。")
            return
        print(f"※ 任务完成：「{title}」" + (f"（{note}）" if note else ""))
        print(self.draw())

    def _apply_patch(self, patch: Dict[str, Any], reason: str,
                     source: str = "player", echo: bool = True) -> Tuple[bool, str]:
        kind = str(patch.get("kind") or "").strip()
        tick = self.tick()
        if kind == "rule":
            ok, msg = self.rules.set_rule(str(patch.get("key", "")), patch.get("value"),
                                          reason=reason, tick=tick, source=source)
        elif kind == "hook":
            ok, msg = self.rules.add_hook(str(patch.get("hook", "")), str(patch.get("expr", "")),
                                          reason=reason, tick=tick, source=source)
        elif kind == "code":
            ok, msg = self.rules.add_code_patch(str(patch.get("source", "")), reason=reason,
                                                tick=tick, source_tag=source)
        elif kind == "simrule":
            ok, msg = self.rules.add_sim_rule(
                str(patch.get("name", "")), str(patch.get("trigger", "")),
                str(patch.get("source", "")),
                description=str(patch.get("description", "")),
                reason=reason, tick=tick, source_tag=source)
        elif kind == "remove_simrule":
            ok, msg = self.rules.remove_sim_rule(str(patch.get("name", "")))
        else:
            ok, msg = False, f"未知的规则改写类型：{kind or '（空）'}"
        if echo:
            print(f"※ {msg}" if ok else f"（世界法则改写失败：{msg}）")
        return bool(ok), str(msg)

    def _npc_rule_view(self, npc: dict, pname: str) -> Dict[str, Any]:
        sim = sim_state(npc)
        rel_value = 0
        exact = False
        try:
            for rel in self.store.relations_for(
                    self.world_id, "npc", str(npc.get("name") or ""), limit=12):
                if rel.get("other_kind") != "player":
                    continue
                same = not pname or str(rel.get("other_name") or "") == pname
                if not same and exact:
                    continue
                try:
                    rel_value = int(rel.get("value") or 0)
                except (TypeError, ValueError, OverflowError):
                    rel_value = 0
                exact = exact or same
                if exact:
                    break
        except Exception:  # noqa: BLE001 - context building must not break a turn
            rel_value = 0
        return {
            "name": str(npc.get("name") or ""),
            "role": str(npc.get("role") or ""),
            "race": str(npc.get("race") or ""),
            "mood": str(npc.get("mood") or ""),
            "status": str(npc.get("status") or ""),
            "hp": int(npc.get("hp") or 0),
            "hp_max": int(npc.get("hp_max") or 0),
            "hostile": int(npc.get("hostile") or 0),
            "x": int(npc.get("x") or 0),
            "y": int(npc.get("y") or 0),
            "relation": rel_value,
            "hunger": round(float(sim.get("hunger", 0)), 1),
            "fatigue": round(float(sim.get("fatigue", 0)), 1),
            "anger": round(float(sim.get("anger", 0)), 1),
        }

    def _rule_context(self, trigger: str, **extra) -> Dict[str, Any]:
        """Snapshot of the world handed to model-written ``rule(ctx)`` code."""
        assert self.player is not None
        self.player.refresh()
        p = self.player.data
        tick = self.tick()
        x, y = int(p.get("x") or 0), int(p.get("y") or 0)
        tile = self.store.get_tile(self.world_id, x, y) or {}
        state = p.get("state") if isinstance(p.get("state"), dict) else {}
        inv = entities.normalize_inventory(state.get("inventory"))
        pname = str(p.get("name") or "")
        near_npcs = [
            self._npc_rule_view(npc, pname)
            for npc in self.store.npcs_near(self.world_id, x, y, 5, limit=12)
        ]
        near_objects = []
        for obj in self.store.objects_near(self.world_id, x, y, 4, limit=10):
            near_objects.append({
                "id": int(obj.get("id") or 0),
                "name": str(obj.get("name") or ""),
                "kind": str(obj.get("kind") or ""),
                "x": int(obj.get("x") or 0),
                "y": int(obj.get("y") or 0),
                "solid": int(obj.get("solid") or 0),
                "desc": str(obj.get("desc") or "")[:200],
            })
        ctx: Dict[str, Any] = {
            "event": trigger,
            "tick": tick,
            "day": tick // 24 + 1,
            "hour": tick % 24,
            "player": {
                "name": pname,
                "x": x,
                "y": y,
                "hp": int(p.get("hp") or 0),
                "hp_max": int(p.get("hp_max") or 0),
                "level": int(p.get("level") or 1),
                "gold": int(p.get("gold") or 0),
                "inventory": dict(inv),
            },
            "tile": {
                "terrain": str(tile.get("terrain") or ""),
                "name": str(tile.get("name") or ""),
                "desc": str(tile.get("desc") or ""),
            },
            "near_npcs": near_npcs,
            "near_objects": near_objects,
        }
        npc_name = str(extra.pop("npc_name", "") or "")
        if npc_name:
            npc = self.store.find_npc_by_name(self.world_id, npc_name)
            if npc:
                ctx["npc"] = self._npc_rule_view(npc, pname)
            else:
                ctx["npc"] = {"name": npc_name, "relation": 0}
        ctx.update(extra)
        return ctx

    def _fire_dynamic_rules(self, trigger: str, **extra) -> List[str]:
        """Run active model-defined rules for one event and apply their effects."""
        rules = getattr(self, "rules", None)
        if rules is None or not getattr(rules, "sim_rules", None):
            return []
        assert self.player is not None
        try:
            ctx = self._rule_context(trigger, **extra)
            results = rules.run_sim_rules(trigger, ctx)
        except Exception as exc:  # noqa: BLE001 - rules must never kill the turn
            if self.logger:
                self.logger.warning("dynamic rules failed on %s: %s", trigger, exc)
            return []
        lines: List[str] = []
        for res in results or []:
            if not isinstance(res, dict):
                continue
            name = str(res.get("name") or "")
            err = str(res.get("error") or "").strip()
            if err:
                text = err if err.startswith("自定义规则") else f"规则「{name}」：{err}"
                lines.append(f"  ※ {text}")
            effects = res.get("effects")
            if not isinstance(effects, list) or not effects:
                continue
            try:
                ectx = EffectContext(self.store, self.world_id, self.wm, self.rules,
                                     self.player, tick=self.tick(), narrator=self.narrator,
                                     actions=self.actions, logger=self.logger)
                applied = apply_program(ectx, {"effects": effects})
            except Exception as exc:  # noqa: BLE001
                applied = [f"规则「{name}」执行失败：{exc}"]
                if self.logger:
                    self.logger.warning("dynamic rule %s apply failed: %s", name, exc)
            finally:
                self.player.refresh()
            for line in applied:
                clean = str(line).strip()
                if not clean:
                    continue
                if clean.startswith("※ "):
                    clean = clean[2:].strip()
                if clean.startswith("· "):
                    clean = clean[2:].strip()
                lines.append(f"  ※ 规则「{name}」：{clean}")
        return lines

    def _show_actions(self) -> None:
        rows = self.actions.replayable_actions()
        if not rows:
            print("还没有学会可重复使用的动作。用 `do <描述>` 尝试你想做的事。")
            return
        print("已学会的动作：")
        for a in rows:
            print(f"  · {a['name']}｜{a['title']}｜{a['description'][:60]}"
                  f"（用过 {a['uses']} 次）")

    def _show_legend(self) -> None:
        """The full symbol table plus whatever the world calls these terrains."""
        from .terrain import TERRAIN
        glossary = self.wm.glossary()
        print("地形符号（全表）：")
        for terrain, (symbol, solid, label) in TERRAIN.items():
            local = glossary.get(symbol) or glossary.get(terrain)
            extra = f"　本地称「{local}」" if local and local != label else ""
            print(f"  {symbol} = {label}（{terrain}，{'不可通行' if solid else '可通行'}）{extra}")
        print(render.object_symbol_legend())
        if glossary:
            print("本世界的地名用词：" + "、".join(f"{k}={v}" for k, v in glossary.items()))

    def _show_rules(self) -> None:
        for line in self.rules.describe():
            print("  " + line)

    # -- individual actions
    def _do_move(self, direction: str) -> None:
        assert self.player is not None
        old_x, old_y = self.player.x, self.player.y
        ok, reason = self.player.move(direction)
        if not ok:
            print(reason)
            self._resolve_npc_turn()
            return
        self.wm.mark_explored(self.player.x, self.player.y)
        self._apply_on_enter()
        for line in self._fire_dynamic_rules("move", from_x=old_x, from_y=old_y):
            print(line)
        self._report_advance(self._move_cost_hours(), mode="local")
        print(self.draw())
        print(self.look())

    def _move_cost_hours(self) -> int:
        """How long a step takes — a world rule, and a hook may rewrite it."""
        assert self.player is not None
        tile = self.store.get_tile(self.world_id, self.player.x, self.player.y) or {}
        hooked = self.rules.call("move_cost", {"terrain": tile.get("terrain", "grass")},
                                 default=None)
        try:
            if hooked is not None:
                return max(0, min(48, int(hooked)))
        except (TypeError, ValueError, OverflowError):
            pass
        try:
            return max(0, min(48, int(self.rules.get("move_cost_hours", 1))))
        except (TypeError, ValueError, OverflowError):
            return 1

    def _apply_on_enter(self) -> None:
        """Let patches and traps react to stepping somewhere."""
        assert self.player is not None
        tile = self.store.get_tile(self.world_id, self.player.x, self.player.y) or {}
        hooked = self.rules.call("on_enter", {"terrain": tile.get("terrain", "grass"),
                                              "x": self.player.x, "y": self.player.y,
                                              "name": tile.get("name", "")}, default=None)
        if not isinstance(hooked, dict):
            return
        if hooked.get("narrative"):
            print(f"  ※ {str(hooked['narrative'])[:200]}")
        if hooked.get("effects"):
            ctx = EffectContext(self.store, self.world_id, self.wm, self.rules, self.player,
                                tick=self.tick(), narrator=self.narrator, actions=self.actions,
                                logger=self.logger)
            for line in apply_program(ctx, {"effects": hooked["effects"]}):
                print("  ·", line)

    def _do_goto(self, tx: int, ty: int) -> None:
        assert self.player is not None
        dx = (tx > self.player.x) - (tx < self.player.x)
        dy = (ty > self.player.y) - (ty < self.player.y)
        if dx == 0 and dy == 0:
            print("你已经在那里了。")
            return
        old_x, old_y = self.player.x, self.player.y
        ok, reason = self.player.move_to(self.player.x + dx, self.player.y + dy)
        if not ok:
            print(reason)
            return
        self.wm.mark_explored(self.player.x, self.player.y)
        self._apply_on_enter()
        for line in self._fire_dynamic_rules("move", from_x=old_x, from_y=old_y):
            print(line)
        self._report_advance(self._move_cost_hours(), mode="local")
        print(self.draw())
        print(self.look())

    def _do_inspect(self, args: List[str]) -> None:
        assert self.player is not None
        if len(args) >= 2:
            try:
                x, y = int(args[0]), int(args[1])
            except ValueError:
                print("坐标必须是整数。")
                return
        else:
            x, y = self.player.x, self.player.y
        # Inspecting a never-generated chunk far away used to materialize three
        # whole chunks (and store 768 tiles + 9 nodes) per command — arbitrary
        # coordinates could grow the save file without bound.  Only allow new
        # materialization within a generous local radius; already-generated
        # chunks remain inspectable from anywhere.
        cs = max(1, int(self.wm.chunk_size))
        cx, cy = (x // cs) * cs, (y // cs) * cs
        if self.store.get_node(self.world_id, LOD_CHUNK, cx, cy) is None:
            limit = max(32, int(self.view_size) * 2)
            if abs(x - self.player.x) > limit or abs(y - self.player.y) > limit:
                print("那里太远，你看不清；先走近或探索到那里。")
                return
        print(render.render_tile_info(self.wm, x, y))

    def _do_talk(self, rest: str) -> None:
        assert self.player is not None
        name, line = "", rest
        tokens = rest.split(maxsplit=1)
        if tokens:
            # If the first word names *anyone* in the world, it is the target —
            # even if they are far away or dead.  Matching only against nearby
            # NPCs silently dropped the name and made you address the corpse
            # lying next to you instead of the person you asked for.
            candidate = tokens[0]
            resolved, ambiguous = entities.match_npc_name(self.store, self.world_id, candidate)
            if ambiguous and len(ambiguous) > 1:
                print("你是指谁？" + "、".join(ambiguous))
                return
            if resolved:
                name = resolved
                line = tokens[1] if len(tokens) > 1 else ""
        npc = self._npc_target(name, verb="交谈")
        if not npc:
            return
        ok, why = entities.can_talk(self.store, self.world_id, npc)
        if not ok:
            self._refuse_talk(npc, why)
            return
        if not line:
            line = "你好。"
        result = self.narrator.talk(self.player, npc, line)
        print(f"{npc['name']}：{result['reply']}")
        if result.get("attacked"):
            print(f"※ {npc['name']}动了手！你受到伤害（HP {self.player.hp}/{self.player.data['hp_max']}）")
        if result.get("mood"):
            from .sim import mood_label
            print(f"（{npc['name']}现在 {mood_label(result['mood'])}）")
        if result.get("quest"):
            print(f"※ 新任务「{result['quest']['title']}」："
                  f"{result['quest'].get('data', {}).get('objective', '')}")
        for line in self._fire_dynamic_rules(
                "talk", npc_name=npc["name"], line=line, reply=str(result.get("reply") or "")):
            print(line)

    def _do_attack(self, name: str) -> None:
        assert self.player is not None
        npc = self._npc_target(name, verb="攻击")
        if not npc:
            return
        result = entities.attack(self.store, self.world_id, self.player, npc, self.tick(),
                                 rules=self.rules)
        for line in result["log"]:
            print(line)
        if result.get("ok"):
            place = self.narrator.place_name(npc["x"], npc["y"])
            flavor = self.narrator.combat_flavor(self.player.data["name"], npc["name"],
                                                 result["result"], place)
            if flavor:
                print(f"…{flavor}")
        if not self.player.alive:
            print("你倒下了。世界仍在运转……")
        print(self.draw())

    def _refuse_talk(self, npc: dict, why: str) -> None:
        """Conversation is gated on state, not left to the model's goodwill.

        The model is willing to befriend whoever you just stabbed, so combat and
        dialogue have to be wired together deterministically; the LLM only
        narrates cases that are actually talkable.
        """
        assert self.player is not None
        if why == "dead":
            print(f"{npc['name']}已经死了，不会回答你。")
            return
        if why == "unconscious":
            cond = npc.get("status") or "失去意识"
            print(f"{npc['name']}（{cond}）无法回应。")
            return
        # hostile
        sim = sim_state(npc)
        print(f"{npc['name']}没有回答——他握着武器，血从伤口往下淌"
              f"（HP {npc['hp']}/{npc['hp_max']}，怒气{sim['anger']:.0f}）。"
              "想让他开口，先想办法让他冷静下来。")
        for line in entities.npc_turn(self.store, self.world_id, npc,
                                      self.player.x, self.player.y, self.tick()):
            print(line)
        self.player.refresh()
        print(self.draw())

    def _npc_target(self, name: str, verb: str = "交谈"):
        """Resolve a talk/attack target, explaining *why* it is not usable.

        "附近没有人" is unhelpful when the person you named is standing four
        tiles away inside a thicket: the player needs to be told the distance
        and the fact that they are not adjacent.
        """
        assert self.player is not None
        npc = entities.find_npc(self.store, self.world_id, name, self.player.x, self.player.y)
        if npc:
            return npc
        if name:
            far = self.store.find_npc_by_name(self.world_id, name)
            if far:
                d = abs(far["x"] - self.player.x) + abs(far["y"] - self.player.y)
                print(f"{name} 在 ({far['x']},{far['y']})，离你 {d} 格，无法{verb}（需要相邻）。")
                return None
            print(f"这里没有叫「{name}」的人。")
            return None
        near = self.store.npcs_near(self.world_id, self.player.x, self.player.y, 6, limit=5)
        if near:
            listing = "，".join(f"{n['name']}[{n['x']},{n['y']}]" for n in near)
            print(f"附近没有相邻的人，无法{verb}。可见：{listing}")
        else:
            print(f"附近没有可{verb}的目标。")
        return None

    def _resolve_npc_turn(self) -> None:
        """Hostile neighbours get their turn.

        This used to scan only the player's own tile — but movement refuses to
        enter an occupied tile, so that set was always empty and NPCs could
        never retaliate.  Adjacency (radius 1) is the correct neighbourhood.
        """
        assert self.player is not None
        for npc in self.store.npcs_near(self.world_id, self.player.x, self.player.y, 1, limit=8):
            for line in entities.npc_turn(self.store, self.world_id, npc,
                                          self.player.x, self.player.y, self.tick()):
                print(line)
        self.player.refresh()

    def _progress(self, lod: int, node: dict, elapsed: int) -> None:
        """Say what the model is working on, so a slow local model is legible
        instead of looking like a freeze."""
        name = {0: "世界", 1: "区域", 2: "子区域", 3: "地块"}.get(lod, "?")
        extra = f"，补算 {elapsed} 小时" if elapsed > 48 else ""
        print(f"  ⟳ 推演{name}「{node.get('name', '')}」{extra} …", flush=True)

    def _advance(self, hours: int, note: str = "", mode: str = "local") -> str:
        """Move time forward; returns what is worth telling the player.

        Ordinary steps use ``mode="local"`` (only the tile you stand in and its
        ancestors), so walking never triggers a minutes-long world-wide sweep.
        ``wait`` uses ``mode="world"`` to catch the rest of the world up.
        """
        assert self.player is not None
        events = self.evolution.advance(hours, self.player.x, self.player.y, mode=mode,
                                        on_scope=self._progress)
        rule_lines = self._fire_dynamic_rules("tick", hours=hours, mode=mode) if hours > 0 else []
        self._resolve_npc_turn()
        self.save()
        lines: List[str] = []
        if note:
            lines.append(note)
        lines.extend(rule_lines)
        if events and cfg_get(self.cfg, "narration.enabled", True):
            self.narrator.narrate_pending(limit=int(cfg_get(self.cfg, "narration.batch", 12)))
        for ev in events[:6]:
            fresh = self.store.get_event(int(ev["id"])) if ev.get("id") else None
            lines.append("※ " + render.format_event(fresh or ev))
        if self.auto_story and self.narrator.current_quest() is None:
            q = self.narrator.maybe_new_story(self.player)
            if q:
                lines.append(f"※ 新任务「{q['title']}」：{q.get('data', {}).get('objective', '')}")
        return "\n".join(lines)

    def _report_advance(self, hours: int, note: str = "", mode: str = "local") -> None:
        msg = self._advance(hours, note, mode=mode)
        if msg:
            print(msg)

    def _auto(self, steps: int) -> None:
        assert self.player is not None
        rng = random.Random(hash_int("auto", self.world_id, self.player.x, self.player.y,
                                     mod=2 ** 31))
        moved = 0
        for _ in range(steps):
            if not self.player.alive:
                break
            dirs = ["w", "d", "s", "a"]
            rng.shuffle(dirs)
            for d in dirs:
                if self.player.move(d)[0]:
                    moved += 1
                    break
            self.wm.mark_explored(self.player.x, self.player.y)
            self.evolution.advance(1, self.player.x, self.player.y, mode="local",
                                   on_scope=self._progress)
            self._resolve_npc_turn()
        self.save()
        print(f"自动探索 {steps} 步（实际移动 {moved} 格），当前座标 ({self.player.x},{self.player.y})")
        print(self.draw())
        print(self.look())

    # -- info
    def _show_story(self) -> None:
        q = self.narrator.current_quest()
        if not q:
            print("当前没有任务。可以 newstory 让说书人生成一条。")
            return
        d = q.get("data") or {}
        print(f"【{q['title']}】")
        print(f"背景：{q['summary']}")
        if d.get("objective"):
            print(f"目标：{d['objective']}")
        if d.get("stakes"):
            print(f"后果：{d['stakes']}")
        if d.get("hint"):
            print(f"线索：{d['hint']}")

    def _show_journal(self, n: int) -> None:
        assert self.player is not None
        if cfg_get(self.cfg, "narration.enabled", True):
            self.narrator.narrate_pending(limit=int(cfg_get(self.cfg, "narration.batch", 12)))
        rows = self.store.recent_events(self.world_id, limit=n, by_tick=True)
        if not rows:
            print("还没有任何记录。")
            return
        for ev in sorted(rows, key=lambda e: (int(e.get("tick") or 0), int(e.get("id") or 0))):
            day, hour = ev["tick"] // 24 + 1, ev["tick"] % 24
            lod = {0: "世界", 1: "区域", 2: "子区域", 3: "地块"}.get(ev["lod"], "?")
            print(f"[第{day}天{hour:02d}时·{lod}] {render.format_event(ev)}")

    def _show_world(self) -> None:
        from . import prompts
        from .genres import get_genre, normalize_touchstones
        world = self.store.get_world(self.world_id)
        data = world.get("data") or {}
        preset = get_genre(prompts.world_field(world, "genre", ""))
        if preset:
            print(f"题材：{preset['label']}")
        print(f"世界：{world['name']}（{world['era']}）")
        premise = prompts.world_field(world, "premise", "")
        if premise:
            print(f"前提：{premise}")
        tension = prompts.world_field(world, "tension", "")
        if tension:
            print(f"矛盾：{tension}")
        hook = prompts.world_field(world, "player_hook", "")
        if hook:
            print(f"来历：{hook}")
        touch = normalize_touchstones(data.get("touchstones"))
        if touch:
            print(f"锚点：{'、'.join(touch)}")
        lore = self.wm.lore_glossary()
        if lore:
            print("专名：" + "；".join(f"{k}={v}" for k, v in list(lore.items())[:5]))
        print(f"魔法：{prompts.world_field(world, 'magic_system')}")
        print(f"科技：{prompts.world_field(world, 'tech_baseline')}")
        print(f"概要：{world['summary']}")
        print("国家：")
        for n in self.store.list_nations(self.world_id):
            print(f"  · {n['name']}｜{n['race']}｜{n['gov']}｜科技 {n['tech']}｜魔法 {n['magic']}"
                  f"｜矿产 {'、'.join(n['resources'])}")
            if n["summary"]:
                print(f"    {n['summary']}")

    def _show_stats(self) -> None:
        stats = self.store.stats(self.world_id)
        print(f"世界数据库：节点{stats['nodes']} 格子{stats['tiles']} 物体{stats['objects']} "
              f"NPC{stats['npcs']} 事件{stats['events']} 国家{stats['nations']}")
        if self.llm.degraded:
            print("⚠ LLM 已降级为 Mock 后端：此后内容为虚构模拟，不是模型输出！")
        print(f"LLM：后端 {self.llm.backend_name}｜实调 {self.llm.stats['calls']}｜"
              f"缓存命中 {self.llm.stats['cache_hits']}｜估算输入 {self.llm.stats['prompt_tokens']} tok｜"
              f"输出 {self.llm.stats['completion_tokens']} tok")
        print(f"LLM 缓存条数：{self.cache.cache_count()}（{self.cache.path}）")

    # ------------------------------------------------------------------- loop
    def run(self, script: Optional[List[str]] = None, echo: bool = True) -> None:
        if script is not None:
            for line in script:
                if echo:
                    print(f"> {line}")
                if not self.execute(line):
                    break
            return
        print(render.render_help())
        print(self.draw())
        print(self.look())
        while True:
            try:
                line = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                break
            line = sanitize_text(line)
            try:
                if not self.execute(line):
                    break
            except Exception as exc:  # noqa: BLE001 - keep the REPL alive
                self.logger.exception("command failed: %s", exc)
                print(f"[错误] {exc}")
        self.save()
