"""Runtime rules and monkey patches.

This is where the model gets to change the *program*, not just the world:

* **rules** are named knobs the engine reads live (speech length, move cost,
  which terrain is passable, evolution bias...).  Changing one changes
  behaviour on the very next action.
* **hooks** are sandboxed lambdas injected at named extension points
  (``can_enter``, ``on_enter``, ``damage``, ``speech``, ``move_cost``,
  ``evolve_bias``).  A hook returning ``None`` means "no opinion, use default".

Both are persisted in the ``patches`` table and re-compiled when the save is
loaded, so a world-changing spell outlives the session.  A patch that fails to
validate or compile is stored **disabled** and reported instead of crashing the
game — the model must never be able to brick a save.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from .sandbox import SandboxError, compile_hook, exec_patch, guard_callable, validate_code

HOOKS = ("can_enter", "on_enter", "damage", "speech", "move_cost", "evolve_bias", "sim_npc")

# Event-driven rules the model writes on the fly (``define_rule`` tool).
# A rule is a sandboxed ``def rule(ctx): return [effect, ...]``; the engine
# runs it after the corresponding world event and applies the returned
# declarative effects through the same checked effect pipeline as actions.
SIM_TRIGGERS = ("move", "tick", "talk", "action")
SIM_TRIGGER_LABELS = {
    "move": "玩家每次成功移动后",
    "tick": "世界时间每推进一段后",
    "talk": "玩家每次与 NPC 对话结束后",
    "action": "玩家每次自由动作生效后",
}
# Only declarative world effects are allowed back out of a dynamic rule.
# Program-changing ops (rule/hook/code/remove_patch/learn) and move_player are
# deliberately excluded so a rule cannot recursively rewrite the rule layer or
# teleport the player without going through a normal action.
SIM_RULE_OPS = (
    "grant", "damage_player", "heal_player", "damage_npc", "heal_npc",
    "set_npc", "relation", "memory", "set_weather", "event",
    "create_object", "update_object", "destroy_object", "set_tile", "move_object",
)
MAX_SIM_RULES = 12
MAX_SIM_EFFECTS = 4
MAX_SIM_RULES_PER_EVENT = 4

DEFAULTS: Dict[str, Any] = {
    "npc_speech_max_chars": 0,      # 0 = unlimited
    "move_cost_hours": 1,
    "damage_multiplier": 1.0,
    "heal_multiplier": 1.0,
    "extra_passable_terrain": [],   # e.g. ["forest"]
    "extra_solid_terrain": [],
    "forbidden_words": [],
    "evolution_bias": "",
    "action_cost_multiplier": 1.0,
    # --- deterministic substrate knobs: the LLM may rewrite any of these -----
    "hunger_rate": 4.0,             # need gained per 24h
    "fatigue_rate": 6.0,
    "anger_rate": 0.5,
    "hostility_cool_hours": 168,   # how long a grudge keeps an NPC hostile
    "morale_rate": 3.0,             # morale lost per 24h
    "eat_at": 65.0,                 # hunger at which an NPC forages
    "starve_at": 90.0,              # hunger at which HP starts dropping
    "starve_hp_loss": 1.0,          # HP per 6h while starving
    "anger_attack_at": 70.0,        # anger at which an adjacent NPC turns hostile
    "mood_override_hours": 12,      # how long an LLM-written mood outranks the formula
    "fire_burnout_hours": 48.0,
    "food_spoil_hours": 72.0,
    "relation_decay": 1.0,          # points per week toward neutral
    # --- recovery / foraging knobs: needs must be able to come back down -----
    "sleep_recovery_rate": 15.0,    # fatigue recovered per 24h while asleep
    "wake_at": 60.0,                # fatigue at which a sleeper wakes up
    "collapse_at": 95.0,            # fatigue at which an awake NPC collapses
    "morale_recover_rate": 5.0,     # morale regained per 24h when not stressed
    "forage_rate": 1.0,             # multiplier on wild/plant foraging relief
    "forage_radius": 5,             # tiles within which a plant can be foraged
}

_RULE_DOC = {
    "npc_speech_max_chars": "int，NPC 一句话最多多少字（0=不限）",
    "move_cost_hours": "int，玩家每走一步消耗的小时数（>=0）",
    "damage_multiplier": "float，所有伤害倍率（>=0）",
    "heal_multiplier": "float，所有治疗倍率（>=0）",
    "extra_passable_terrain": "list[str]，额外可通行的地形名（如 forest）",
    "extra_solid_terrain": "list[str]，额外不可通行的地形名",
    "forbidden_words": "list[str]，NPC 对话中禁止出现的词，出现则被替换为***",
    "evolution_bias": "str，附加到所有演化提示词里的世界走向指令",
    "action_cost_multiplier": "float，自由动作耗时倍率",
    "hunger_rate": "float 0-50，NPC 每 24h 增长的饥饿",
    "fatigue_rate": "float 0-50，每 24h 增长的疲惫",
    "morale_rate": "float 0-50，每 24h 流失的士气",
    "eat_at": "float 0-100，饥饿到多少会去找吃的",
    "starve_at": "float 0-100，饥饿到多少开始掉血",
    "starve_hp_loss": "float 0-10，挨饿时每 6h 掉多少血",
    "anger_attack_at": "float 0-100，愤怒到多少会动手",
    "mood_override_hours": "int 0-240，LLM 指定的情绪压过公式多久",
    "fire_burnout_hours": "float 0-1000，火多久烧尽",
    "food_spoil_hours": "float 0-1000，食物多久腐败",
    "relation_decay": "float 0-5，关系每周向中立回落多少",
    "sleep_recovery_rate": "float 0-100，睡着时每 24h 恢复的疲惫",
    "wake_at": "float 0-100，疲惫降到多少会醒来",
    "collapse_at": "float 0-100，疲惫升到多少会昏睡",
    "morale_recover_rate": "float 0-50，不饥不累时每 24h 回升的士气",
    "forage_rate": "float 0-10，野外/植株采集的饱食倍率",
    "forage_radius": "int 0-12，能采到植株的格数范围",
}

_RULE_BOUNDS = {
    "npc_speech_max_chars": (0, 2000),
    "move_cost_hours": (0, 48),
    "damage_multiplier": (0.0, 20.0),
    "heal_multiplier": (0.0, 20.0),
    "action_cost_multiplier": (0.0, 50.0),
    "hunger_rate": (0.0, 50.0), "fatigue_rate": (0.0, 50.0), "morale_rate": (0.0, 50.0),
    "anger_rate": (0.0, 50.0), "hostility_cool_hours": (0, 8760),
    "eat_at": (0.0, 100.0), "starve_at": (0.0, 100.0), "anger_attack_at": (0.0, 100.0),
    "starve_hp_loss": (0.0, 10.0),
    "mood_override_hours": (0, 240),
    "fire_burnout_hours": (0.0, 1000.0), "food_spoil_hours": (0.0, 1000.0),
    "relation_decay": (0.0, 5.0),
    "sleep_recovery_rate": (0.0, 100.0), "wake_at": (0.0, 100.0),
    "collapse_at": (0.0, 100.0), "morale_recover_rate": (0.0, 50.0),
    "forage_rate": (0.0, 10.0), "forage_radius": (0, 12),
}


# Models rarely reproduce our exact identifiers ("hunger_rate" came back as
# "hunger_growth_multiplier").  Rejecting a plausible synonym silently would be
# the worst outcome: the world simply would not change and nobody would know.
_RULE_ALIASES: Dict[str, str] = {
    "hunger_growth_multiplier": "hunger_rate", "hunger_growth": "hunger_rate",
    "hunger_multiplier": "hunger_rate", "hunger_increase_rate": "hunger_rate",
    "starvation_rate": "hunger_rate", "hunger_speed": "hunger_rate",
    "fatigue_growth_multiplier": "fatigue_rate", "fatigue_growth": "fatigue_rate",
    "fatigue_multiplier": "fatigue_rate", "exhaustion_rate": "fatigue_rate",
    "morale_decay_rate": "morale_rate", "morale_loss_rate": "morale_rate",
    "morale_growth": "morale_rate",
    "anger_decay_rate": "anger_rate", "anger_growth": "anger_rate",
    "eat_threshold": "eat_at", "forage_at": "eat_at", "hunger_eat_threshold": "eat_at",
    "starvation_threshold": "starve_at", "starve_threshold": "starve_at",
    "starve_damage": "starve_hp_loss", "starvation_damage": "starve_hp_loss",
    "anger_attack_threshold": "anger_attack_at", "violence_threshold": "anger_attack_at",
    "speech_limit": "npc_speech_max_chars", "npc_speech_limit": "npc_speech_max_chars",
    "max_speech_chars": "npc_speech_max_chars", "speech_max_length": "npc_speech_max_chars",
    "movement_cost_hours": "move_cost_hours", "move_cost": "move_cost_hours",
    "damage_multiplier_global": "damage_multiplier", "global_damage_multiplier": "damage_multiplier",
    "fire_duration_hours": "fire_burnout_hours", "fire_lifetime": "fire_burnout_hours",
    "food_spoil_time": "food_spoil_hours", "spoil_hours": "food_spoil_hours",
    "relationship_decay": "relation_decay", "relation_decay_rate": "relation_decay",
    "fatigue_recovery_rate": "sleep_recovery_rate", "sleep_recovery": "sleep_recovery_rate",
    "rest_recovery_rate": "sleep_recovery_rate", "fatigue_recover_rate": "sleep_recovery_rate",
    "wake_fatigue": "wake_at", "wake_threshold": "wake_at", "wake_fatigue_at": "wake_at",
    "collapse_threshold": "collapse_at", "collapse_fatigue": "collapse_at",
    "collapse_fatigue_at": "collapse_at", "exhaustion_threshold": "collapse_at",
    "morale_recovery_rate": "morale_recover_rate", "morale_recovery": "morale_recover_rate",
    "morale_restore_rate": "morale_recover_rate", "morale_regain_rate": "morale_recover_rate",
    "forage_multiplier": "forage_rate", "foraging_rate": "forage_rate",
    "forage_range": "forage_radius", "forage_distance": "forage_radius",
}

# vocabulary so "threshold" can find "at", "growth" can find "rate", ...
_RULE_SYNONYMS = {
    "rate": {"rate", "growth", "speed", "multiplier", "perday", "perhour", "coef", "coefficient"},
    "at": {"at", "threshold", "limit", "point", "level", "when"},
    "hours": {"hours", "hour", "duration", "time", "lifetime"},
    "loss": {"loss", "damage", "drain", "cost"},
    "multiplier": {"multiplier", "factor", "scale", "ratio"},
}


def resolve_rule_key(key: str) -> Optional[str]:
    """Map a model-invented rule name onto a real one, or None."""
    if not key:
        return None
    raw = str(key).strip().strip("'\"")
    norm = raw.lower().replace("-", "_").replace(" ", "_")
    if norm in DEFAULTS:
        return norm
    if norm in _RULE_ALIASES:
        return _RULE_ALIASES[norm]
    tokens = [t for t in norm.split("_") if t]
    if not tokens:
        return None
    best, best_score = None, 0.0
    for canonical in DEFAULTS:
        want = canonical.split("_")
        hits = 0.0
        for w in want:
            pool = _RULE_SYNONYMS.get(w, {w})
            if any(t in pool or t == w for t in tokens):
                hits += 1.0
        score = hits / len(want)
        if score > best_score:
            best, best_score = canonical, score
    return best if best_score >= 0.75 else None


class RuntimeRules:
    def __init__(self, store, world_id: int, logger=None):
        self.store = store
        self.world_id = world_id
        self.logger = logger
        self.rules: Dict[str, Any] = dict(DEFAULTS)
        self.hooks: Dict[str, Callable] = {}
        self.sources: Dict[str, dict] = {}   # target -> patch row
        self.api: Dict[str, Any] = {}
        self.code_errors: List[str] = []
        self.patch_failures: List[str] = []
        self.failures: List[str] = []   # rejected stuff worth showing the player
        self.sim_rules: Dict[str, dict] = {}
        self.sim_errors: List[str] = []
        self.load()

    def record_failure(self, msg: str) -> None:
        """Record a rejected rule/evolution change so it is visible, not silent."""
        text = str(msg or "").strip()
        if not text:
            return
        if text not in self.failures:
            self.failures.append(text)
            del self.failures[:-20]
        if self.logger:
            self.logger.warning("rejected change: %s", text)

    def bind_api(self, api: Dict[str, Any]) -> None:
        """Hand the patch layer the surface it may monkey-patch.

        ``api`` exposes set_rule / add_hook / register_action / log plus small
        read-only snapshots.  Code patches are re-run on every load, so whatever
        they install comes back with the save.
        """
        self.api = dict(api)

        def _set(key, value, reason="", tick=None):
            # a rejected rule inside a patch must be visible, never silent
            ok, msg = self.set_rule(str(key), value, reason=str(reason),
                                    tick=self._tick() if tick is None else int(tick),
                                    source="code")
            if not ok and (not self.patch_failures or self.patch_failures[-1] != msg):
                self.patch_failures.append(msg)
            return ok

        self.api["set_rule"] = _set
        self.api["add_hook"] = lambda hook, fn, reason="": self.add_hook_callable(
            str(hook), fn, reason=str(reason))
        self.api["rules"] = self.rules

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        self.rules = dict(DEFAULTS)
        self.hooks = {}
        self.sources = {}
        self.code_errors = []
        self.sim_rules = {}
        self.sim_errors = []
        code_rows = []
        for row in self.store.list_patches(self.world_id, enabled_only=True):
            if row["kind"] == "rule":
                value = _loads(row["value_json"], None)
                ok, _ = self.validate_rule(row["target"], value)
                if ok:
                    self.rules[row["target"]] = value
                    self.sources[row["target"]] = row
                elif self.logger:
                    self.logger.warning("ignoring out-of-range rule %s=%r", row["target"], value)
            elif row["kind"] == "hook":
                try:
                    self.hooks[row["target"]] = compile_hook(row["expr"])
                    self.sources[row["target"]] = row
                except SandboxError as exc:
                    # a broken patch must never take the save down with it
                    self.store.disable_patch(row["id"])
                    self.store.commit()
                    if self.logger:
                        self.logger.error("disabled broken hook %s: %s", row["target"], exc)
            elif row["kind"] == "simrule":
                self._load_sim_rule(row)
            elif row["kind"] == "code":
                code_rows.append(row)
        for row in code_rows:
            self._run_code(row, reapply=True)

    def _tick(self) -> int:
        try:
            return int(self.store.get_world_tick(self.world_id))
        except Exception:  # noqa: BLE001
            return 0

    def _run_code(self, row: dict, reapply: bool = False) -> Tuple[bool, str]:
        source = row.get("expr") or ""
        if not self.api:
            return True, ""   # nothing bound yet; will run on bind
        try:
            exec_patch(source, {"api": self.api})
        except SandboxError as exc:
            self.store.disable_patch(int(row["id"]))
            self.store.commit()
            msg = f"代码补丁被沙箱拒绝并已停用：{exc}"
            self.code_errors.append(msg)
            if self.logger:
                self.logger.error(msg)
            return False, msg
        except Exception as exc:  # noqa: BLE001 - a patch bug must not kill the game
            # A deterministic patch that raises will raise on every load; disable
            # it once instead of re-running broken code every time the save opens.
            if row.get("id") is not None:
                self.store.disable_patch(int(row["id"]))
            self.store.commit()
            msg = f"代码补丁运行出错并已停用：{exc}"
            self.code_errors.append(msg)
            if self.logger:
                self.logger.error(msg)
            return False, msg
        if self.logger:
            self.logger.info("code patch #%s applied%s", row["id"], " (reload)" if reapply else "")
        return True, ""

    def run_code_patches(self) -> None:
        for row in self.store.list_patches(self.world_id, enabled_only=True):
            if row["kind"] == "code":
                self._run_code(row, reapply=True)

    # ------------------------------------------------------ dynamic sim rules
    @staticmethod
    def compile_sim_rule(trigger: str, source: str) -> Callable[[Dict[str, Any]], Any]:
        """Compile and validate a model-written ``def rule(ctx): ...`` rule."""
        trig = str(trigger or "").strip().lower()
        if trig not in SIM_TRIGGERS:
            raise SandboxError(f"未知触发事件 {trigger!r}（可用：{', '.join(SIM_TRIGGERS)}）")
        src = str(source or "").strip()
        if not src:
            raise SandboxError("规则代码不能为空，必须定义 def rule(ctx): ...")
        err = validate_code(src, extra_names={"ctx"})
        if err:
            raise SandboxError(err)
        ns = exec_patch(src)
        fn = ns.get("rule")
        if not callable(fn):
            raise SandboxError("规则代码必须定义函数 def rule(ctx): 并返回效果字典列表")
        code = getattr(fn, "__code__", None)
        if code is not None and int(getattr(code, "co_argcount", 0)) < 1:
            raise SandboxError("rule 必须接受一个参数 ctx，例如 def rule(ctx):")
        return guard_callable(fn)

    @classmethod
    def validate_sim_rule(cls, trigger: str, source: str) -> Tuple[bool, str]:
        try:
            cls.compile_sim_rule(trigger, source)
        except SandboxError as exc:
            return False, str(exc)
        except Exception as exc:  # noqa: BLE001 - top-level patch error
            return False, f"规则代码初始化失败：{exc}"
        return True, ""

    def _load_sim_rule(self, row: dict) -> None:
        name = str(row.get("target") or "").strip()
        if not name:
            return
        if len(self.sim_rules) >= MAX_SIM_RULES:
            self.store.disable_patch(int(row["id"]))
            self.store.commit()
            msg = f"自定义规则「{name}」超出上限 {MAX_SIM_RULES}，已停用"
            self.sim_errors.append(msg)
            if self.logger:
                self.logger.warning(msg)
            return
        meta = _loads(row.get("value_json"), {})
        if not isinstance(meta, dict):
            meta = {}
        trigger = str(meta.get("trigger") or "").strip().lower()
        try:
            fn = self.compile_sim_rule(trigger, row.get("expr") or "")
        except Exception as exc:  # noqa: BLE001 - one broken rule must not kill the save
            self.store.disable_patch(int(row["id"]))
            self.store.commit()
            msg = f"自定义规则「{name}」无法载入并已停用：{exc}"
            self.sim_errors.append(msg)
            if self.logger:
                self.logger.error(msg)
            return
        self.sim_rules[name] = {
            "name": name,
            "trigger": trigger,
            "description": str(meta.get("description") or "").strip()[:160],
            "source": str(row.get("expr") or ""),
            "reason": str(row.get("reason") or ""),
            "fn": fn,
            "id": row.get("id"),
        }

    def sim_rule_slot_error(self, name: str) -> str:
        nm = str(name or "").strip()[:24]
        if nm and nm not in self.sim_rules and len(self.sim_rules) >= MAX_SIM_RULES:
            return (f"自定义规则已达上限 {MAX_SIM_RULES} 条，"
                    "请先用 remove_rule 解除一条旧规则")
        return ""

    def has_sim_rule(self, name: str) -> bool:
        nm = str(name or "").strip()[:24]
        if not nm:
            return False
        if nm in self.sim_rules:
            return True
        for row in self.store.list_patches(self.world_id, enabled_only=True):
            if row.get("kind") == "simrule" and str(row.get("target") or "") == nm:
                return True
        return False

    def add_sim_rule(self, name: str, trigger: str, source: str,
                     description: str = "", reason: str = "", tick: int = 0,
                     source_tag: str = "llm") -> Tuple[bool, str]:
        nm = str(name or "").strip()[:24]
        if not nm:
            return False, "自定义规则缺少 name"
        trig = str(trigger or "").strip().lower()
        if trig not in SIM_TRIGGERS:
            return False, f"未知触发事件 {trigger!r}（可用：{', '.join(SIM_TRIGGERS)}）"
        slot_err = self.sim_rule_slot_error(nm)
        if slot_err:
            return False, slot_err
        src = str(source or "").strip()
        ok, err = self.validate_sim_rule(trig, src)
        if not ok:
            return False, f"规则代码被沙箱拒绝：{err}"
        try:
            fn = self.compile_sim_rule(trig, src)
        except Exception as exc:  # noqa: BLE001
            return False, f"规则代码被沙箱拒绝：{exc}"
        desc = str(description or "").strip()[:160]
        meta = {"trigger": trig, "description": desc}
        self.store.upsert_patch(self.world_id, "simrule", nm, value=meta,
                                expr=src, reason=str(reason or "")[:200],
                                source=source_tag, tick=tick)
        self.store.commit()
        row = self.store.get_patch(self.world_id, "simrule", nm) or {}
        self.sim_rules[nm] = {
            "name": nm,
            "trigger": trig,
            "description": desc,
            "source": src,
            "reason": str(reason or "")[:200],
            "fn": fn,
            "id": row.get("id"),
        }
        label = SIM_TRIGGER_LABELS.get(trig, trig)
        suffix = f"（{desc}）" if desc else ""
        return True, f"自定义规则「{nm}」已生效：{label}自动执行{suffix}"

    def remove_sim_rule(self, name: str) -> Tuple[bool, str]:
        nm = str(name or "").strip()[:24]
        if not nm:
            return False, "缺少要解除的规则名"
        row = self.store.get_patch(self.world_id, "simrule", nm)
        if not row:
            for cand in self.store.list_patches(self.world_id, enabled_only=False):
                if (cand.get("kind") == "simrule"
                        and str(cand.get("target") or "").lower() == nm.lower()):
                    row = cand
                    break
        if not row:
            active = "、".join(sorted(self.sim_rules)) or "（无）"
            return False, f"没有名为「{nm}」的自定义规则（现有：{active}）"
        self.store.delete_patch(int(row["id"]))
        self.store.commit()
        self.sim_rules.pop(str(row.get("target") or nm), None)
        return True, f"自定义规则「{row.get('target') or nm}」已解除"

    def list_sim_rules(self) -> List[dict]:
        out = []
        for name, spec in self.sim_rules.items():
            out.append({"name": name, "trigger": spec.get("trigger", ""),
                        "description": spec.get("description", ""),
                        "reason": spec.get("reason", ""),
                        "source": spec.get("source", "")})
        return out

    def _disable_sim_rule(self, name: str, msg: str) -> None:
        spec = self.sim_rules.pop(name, None)
        if spec and spec.get("id") is not None:
            self.store.disable_patch(int(spec["id"]))
            self.store.commit()
        if msg not in self.sim_errors:
            self.sim_errors.append(msg)
            del self.sim_errors[:-20]
        if self.logger:
            self.logger.error(msg)

    @staticmethod
    def clean_sim_effects(raw: Any) -> Tuple[List[dict], str]:
        """Filter a rule's return value to allowlisted declarative effects."""
        if raw is None:
            return [], ""
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            return [], "规则必须返回效果字典列表（或空列表）"
        out: List[dict] = []
        bad_ops: List[str] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            op = str(item.get("op") or "").strip()
            if op not in SIM_RULE_OPS:
                bad_ops.append(op or "?")
                continue
            clean: Dict[str, Any] = {}
            for k, v in item.items():
                if not isinstance(k, str) or not k or k.startswith("_") or k == "op":
                    continue
                if isinstance(v, str):
                    clean[k] = v[:200]
                elif isinstance(v, (int, float, bool)) or v is None:
                    clean[k] = v
            clean["op"] = op
            out.append(clean)
            if len(out) >= MAX_SIM_EFFECTS:
                break
        note = ""
        if bad_ops:
            note = "忽略了不允许的效果：" + "、".join(sorted(set(bad_ops))[:3])
        return out, note

    def run_sim_rules(self, trigger: str, ctx: Dict[str, Any]) -> List[dict]:
        """Execute active rules for one event; never lets user code crash play."""
        trig = str(trigger or "").strip().lower()
        results: List[dict] = []
        fired = 0
        for name, spec in list(self.sim_rules.items()):
            if spec.get("trigger") != trig:
                continue
            if fired >= MAX_SIM_RULES_PER_EVENT:
                results.append({"name": name, "effects": [],
                                "error": f"单次事件最多执行 {MAX_SIM_RULES_PER_EVENT} 条规则，本条已跳过"})
                continue
            fired += 1
            try:
                raw = spec["fn"](copy.deepcopy(ctx))
            except Exception as exc:  # noqa: BLE001 - rule bugs must not kill the turn
                msg = f"自定义规则「{name}」运行出错并已停用：{exc}"
                self._disable_sim_rule(name, msg)
                results.append({"name": name, "effects": [], "error": msg})
                continue
            effects, note = self.clean_sim_effects(raw)
            results.append({"name": name, "effects": effects, "error": note})
        return results

    @staticmethod
    def _code_target(name: Optional[str], source: str) -> str:
        tag = "".join(ch for ch in str(name or "").strip() if ch.isalnum() or ch in "_-")[:24]
        if not tag:
            import hashlib
            tag = hashlib.sha1(source.strip().encode("utf-8")).hexdigest()[:10]
        return f"code:{tag}"

    def add_code_patch(self, source: str, reason: str = "", tick: int = 0,
                       source_tag: str = "llm", name: Optional[str] = None) -> Tuple[bool, str]:
        err = validate_code(source, extra_names={"api"})
        if err:
            return False, f"代码补丁被沙箱拒绝：{err}"
        # every patch gets its own stable slot: a second patch must never
        # silently overwrite the first one
        target = self._code_target(name, source)
        before = len(self.patch_failures)
        self.store.upsert_patch(self.world_id, "code", target, expr=source.strip(),
                                reason=reason[:200], source=source_tag, tick=tick)
        self.store.commit()
        row = self.store.get_patch(self.world_id, "code", target)
        ok, msg = self._run_code(row or {}, reapply=True)
        if not ok:
            return False, msg
        new_failures = list(dict.fromkeys(self.patch_failures[before:]))
        if new_failures:
            return True, ("代码补丁已生效，但其中有条目被拒绝："
                          + "；".join(new_failures[:3]))
        return True, "代码补丁已生效"

    def add_hook_callable(self, hook: str, fn: Callable, reason: str = "") -> bool:
        """In-memory hook registration (used by code patches; re-created on load)."""
        if hook not in HOOKS or not callable(fn):
            return False
        self.hooks[hook] = guard_callable(fn)
        return True

    # --------------------------------------------------------------- queries
    def get(self, key: str, default: Any = None) -> Any:
        return self.rules.get(key, DEFAULTS.get(key, default))

    def call(self, hook: str, ctx: Dict[str, Any], default: Any = None) -> Any:
        fn = self.hooks.get(hook)
        if fn is None:
            return default
        try:
            out = fn(ctx)
        except Exception as exc:  # noqa: BLE001 - a bad hook must not crash play
            if self.logger:
                self.logger.warning("hook %s raised: %s", hook, exc)
            return default
        return default if out is None else out

    def is_terrain_passable(self, terrain: str, base_passable: bool) -> bool:
        if terrain in (self.get("extra_passable_terrain") or []):
            return True
        if terrain in (self.get("extra_solid_terrain") or []):
            return False
        return base_passable

    def sanitize_speech(self, text: str) -> str:
        text = text or ""
        limit = int(self.get("npc_speech_max_chars") or 0)
        if limit > 0 and len(text) > limit:
            text = text[:limit]
        for word in (self.get("forbidden_words") or []):
            if word and word in text:
                text = text.replace(word, "***")
        return text

    # ---------------------------------------------------------------- writes
    @staticmethod
    def validate_rule(key: str, value: Any) -> Tuple[bool, str]:
        if key not in DEFAULTS:
            return False, f"未知规则 {key}（可用：{', '.join(sorted(DEFAULTS))}）"
        bounds = _RULE_BOUNDS.get(key)
        if bounds:
            try:
                num = float(value)
            except (TypeError, ValueError, OverflowError):
                return False, f"{key} 需要数值"
            lo, hi = bounds
            if not (lo <= num <= hi):
                return False, f"{key} 需在 [{lo},{hi}] 内"
            value = int(num) if isinstance(DEFAULTS[key], int) else num
        if key in ("extra_passable_terrain", "extra_solid_terrain", "forbidden_words"):
            if not isinstance(value, list):
                return False, f"{key} 需要字符串数组"
            value = [str(v)[:24] for v in value][:12]
        if key in ("evolution_bias",) and not isinstance(value, str):
            return False, "evolution_bias 需要字符串"
        return True, ""

    def set_rule(self, key: str, value: Any, reason: str = "", tick: int = 0,
                 source: str = "llm") -> Tuple[bool, str]:
        canonical = resolve_rule_key(key)
        if canonical is None:
            msg = f"未知规则 {key}（可用：{', '.join(sorted(DEFAULTS))}）"
            self.patch_failures.append(msg)
            return False, msg
        if canonical != str(key).strip():
            if self.logger:
                self.logger.info("rule %r resolved to %r", key, canonical)
        key = canonical
        ok, msg = self.validate_rule(key, value)
        if not ok:
            self.patch_failures.append(msg)
            return False, msg
        if key in _RULE_BOUNDS:
            lo, hi = _RULE_BOUNDS[key]
            num = float(value)
            value = int(num) if isinstance(DEFAULTS[key], int) else num
        if key in ("extra_passable_terrain", "extra_solid_terrain", "forbidden_words"):
            value = [str(v)[:24] for v in value][:12]
        self.store.upsert_patch(self.world_id, "rule", key, value=value, reason=reason[:200],
                                source=source, tick=tick)
        self.store.commit()
        self.rules[key] = value
        self.sources[key] = self.store.get_patch(self.world_id, "rule", key) or {}
        return True, f"{key} = {value!r}"

    def add_hook(self, hook: str, expr: str, reason: str = "", tick: int = 0,
                 source: str = "llm") -> Tuple[bool, str]:
        if hook not in HOOKS:
            return False, f"未知钩子 {hook}（可用：{', '.join(HOOKS)}）"
        try:
            fn = compile_hook(expr)
        except SandboxError as exc:
            return False, f"钩子被沙箱拒绝：{exc}"
        self.store.upsert_patch(self.world_id, "hook", hook, expr=expr.strip(), reason=reason[:200],
                                source=source, tick=tick)
        self.store.commit()
        self.hooks[hook] = fn
        self.sources[hook] = self.store.get_patch(self.world_id, "hook", hook) or {}
        return True, f"钩子 {hook} 已生效"

    def remove(self, target: str) -> bool:
        t = str(target or "").strip()
        row = self.sources.get(t)
        if not row and t in ("code", "codepatch", "code_patch"):
            # legacy single-slot call: drop the oldest code patch
            codes = self.code_patches()
            row = codes[0] if codes else None
        if not row:
            row = self.store.get_patch(self.world_id, "code", t)
        if not row:
            row = self.store.get_patch(self.world_id, "code", f"code:{t}")
        if not row:
            for cand in self.store.list_patches(self.world_id, enabled_only=True):
                if cand["kind"] == "code" and cand["target"].split(":", 1)[-1] == t:
                    row = cand
                    break
        if not row:
            return False
        self.store.delete_patch(int(row["id"]))
        self.store.commit()
        self.load()
        return True

    def code_patches(self) -> List[dict]:
        return [r for r in self.store.list_patches(self.world_id, enabled_only=True)
                if r["kind"] == "code"]

    # --------------------------------------------------------------- digests
    def rules_digest(self) -> str:
        diffs = {k: v for k, v in self.rules.items() if v != DEFAULTS.get(k)}
        base = ("；".join(f"{k}={v!r}" for k, v in diffs.items())
                if diffs else "（全部为默认值）")
        sims = self.list_sim_rules()
        if sims:
            base += "；已生效自定义规则：" + "；".join(
                f"{r['name']}[{r['trigger']}] {r['description'] or '（无说明）'}"
                for r in sims)
        return base

    def describe(self) -> List[str]:
        out = []
        for key, value in self.rules.items():
            mark = " (改)" if value != DEFAULTS.get(key) else ""
            out.append(f"规则 {key} = {value!r}{mark}")
        for hook in self.hooks:
            row = self.sources.get(hook) or {}
            out.append(f"钩子 {hook} = {row.get('expr', '')}   ← {row.get('reason', '')}")
        for row in self.code_patches():
            out.append(f"代码补丁 #{row['id']} ← {row.get('reason', '')}\n"
                       + "\n".join("    " + ln for ln in (row.get("expr") or "").splitlines()))
        for name, spec in self.sim_rules.items():
            out.append(f"自定义规则「{name}」[{spec.get('trigger', '')}] "
                       f"{spec.get('description', '')} ← {spec.get('reason', '')}\n"
                       + "\n".join("    " + ln for ln in
                                    str(spec.get("source", "")).splitlines()))
        for err in self.code_errors:
            out.append(f"⚠ {err}")
        for err in self.sim_errors:
            out.append(f"⚠ {err}")
        for fail in self.failures:
            out.append(f"⚠ 被拒：{fail}")
        return out

    @staticmethod
    def doc() -> str:
        return "；".join(f"{k}: {v}" for k, v in _RULE_DOC.items())

    @staticmethod
    def hooks_doc() -> str:
        return (
            "can_enter(ctx{terrain,kind,has_object,x,y})->True/False/None；"
            "on_enter(ctx{terrain,x,y})->效果字典或None；"
            "damage(ctx{attacker,defender,base})->int或None；"
            "speech(ctx{npc,reply,mood})->str或None；"
            "move_cost(ctx{terrain})->int或None；"
            "evolve_bias(ctx{lod,name})->str或None。返回 None 表示沿用默认行为。"
        )


def _loads(text: Optional[str], default: Any) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default
