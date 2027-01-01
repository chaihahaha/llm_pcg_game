"""The deterministic substrate: cheap, always-on micro-simulation.

Division of labour
------------------
The LLM is bad value for "is this NPC hungry" and "how long until it calms
down": it is slow (30-45 s per call), non-deterministic and imprecise.  Those
are *numbers*, and numbers belong to code.

So the world's trivial continuity is a plain simulation:

* closed-form integration — a 200-hour jump is **one** O(NPC) pass, not 200
  passes over every NPC,
* thresholds produce *discrete* consequences (eat, collapse, attack, die),
  with events timestamped at the interpolated moment they were crossed,
* it writes to the database like everything else, so it becomes history.

Then the LLM sits on top of it and does what it is actually good at:

1. **initialises** the substrate (an NPC's temperament, what it wants),
2. **reads** it as a numeric digest and turns it into meaning/narrative,
3. **perturbs** it at the per-NPC level through the ``sim_npc`` hook,
4. **rewrites** it wholesale through rules/hooks/code patches.

The result is a world that keeps living with zero LLM calls, and gets its
fantasy colour from the model rather than its arithmetic.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .rng import hash_unit

# needs live in npcs.state_json["sim"] so no schema migration is needed
FIELDS = ("hunger", "fatigue", "anger", "morale")

DEFAULT_SIM: Dict[str, float] = {
    "hunger": 20.0, "fatigue": 20.0, "anger": 0.0, "morale": 55.0,
    "meal_tick": 0, "mood_override": "", "mood_override_tick": -10 ** 9,
    "goal": "", "condition": "", "starving_since": -1, "warned": [],
}

EMPTY_VALUES = {"", "无", "none", "null", "n/a", "-", "未知"}

FOOD_KINDS = {"food", "crop", "meat", "ration"}
PLANT_KINDS = {"plant"}
# Only real food spoils; a plant is alive and must not turn into "rot".
SPOIL_KINDS = {"food", "meat", "ration"}
FIRE_KINDS = {"fire", "campfire", "flame", "brazier"}
FORAGE_TERRAIN = {"grass", "tall_grass", "farm", "forest", "swamp"}
FOOD_RELIEF = 60.0
FORAGE_PLANT_RELIEF = 40.0
FORAGE_TERRAIN_RELIEF = 20.0
MORALE_STRESS_HUNGER = 65.0
MORALE_STRESS_FATIGUE = 80.0

# canonical condition names (stored in state["sim"]["condition"])
COND_SLEEPING = "sleeping"
COND_ENRAGED = "enraged"
COND_LABELS = {COND_SLEEPING: "昏睡", COND_ENRAGED: "暴怒"}

# Mood is a *computed state enum*, not prose: the model is the one that phrases
# it.  Keys are stable identifiers so nothing in the engine authors world text.
MOOD_BY_STATE = (
    ("weak", lambda s, hp, mx: mx and hp / mx <= 0.3),
    ("angry", lambda s, hp, mx: s["anger"] >= 60),
    ("hungry", lambda s, hp, mx: s["hunger"] >= 70),
    ("weary", lambda s, hp, mx: s["fatigue"] >= 80),
    ("despairing", lambda s, hp, mx: s["morale"] <= 25),
    ("glad", lambda s, hp, mx: s["morale"] >= 75),
)

MOOD_LABELS = {
    "calm": "平静", "glad": "喜悦", "angry": "愤怒", "hungry": "饥饿",
    "weary": "疲惫", "weak": "虚弱", "despairing": "绝望", "wary": "警惕",
    "anxious": "焦虑", "determined": "坚定", "relieved": "安心",
}
_MOOD_ALIASES = {
    "calm": ("calm", "neutral", "平静", "冷静", "平和", "淡然", "中立", "普通", "正常"),
    "glad": ("glad", "happy", "pleased", "喜悦", "高兴", "开心", "愉快", "欣喜", "兴奋"),
    "angry": ("angry", "furious", "enraged", "愤怒", "生气", "恼怒", "暴怒", "怒"),
    "hungry": ("hungry", "starving", "饥饿", "饿"),
    "weary": ("weary", "tired", "exhausted", "疲惫", "疲倦", "劳累", "困倦", "精疲力尽"),
    "weak": ("weak", "injured", "虚弱", "衰弱", "无力", "受伤"),
    "despairing": ("despairing", "hopeless", "sad", "绝望", "沮丧", "悲伤", "消沉"),
    "wary": ("wary", "suspicious", "cautious", "警惕", "警觉", "戒备", "谨慎"),
    "anxious": ("anxious", "worried", "nervous", "焦虑", "不安", "担忧", "紧张"),
    "determined": ("determined", "resolute", "坚定", "决意", "果断", "坚毅"),
    "relieved": ("relieved", "安心", "放松", "释然", "如释重负"),
}
_MOOD_LOOKUP: Dict[str, str] = {}
for _canon, _aliases in _MOOD_ALIASES.items():
    for _a in _aliases:
        _MOOD_LOOKUP[_a] = _canon


def normalize_mood(value: Any) -> Optional[str]:
    """Map a model-authored mood onto the canonical enum, or None if unknown.

    ``"wary_exhausted"`` or ``"若有所思"`` are not moods the renderer knows how
    to show, so they are rejected at the storage boundary instead of leaking
    English/compound labels into the UI.
    """
    if value is None:
        return None
    raw = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if not raw or raw in EMPTY_VALUES:
        return None
    if raw in _MOOD_LOOKUP:
        return _MOOD_LOOKUP[raw]
    if raw in MOOD_LABELS:
        return raw
    # try the first segment of a compound ("wary_exhausted" -> "wary" is still
    # ambiguous, so only exact single tokens or Chinese aliases are accepted)
    return _MOOD_LOOKUP.get(raw)


def mood_label(mood: Any) -> str:
    """Chinese display label for a stored mood (canonical or legacy)."""
    if mood is None:
        return ""
    raw = str(mood).strip()
    if not raw:
        return ""
    canon = normalize_mood(raw)
    return MOOD_LABELS.get(canon, raw[:16]) if canon else raw[:16]


def condition_label(cond: Any) -> str:
    raw = str(cond or "").strip()
    return COND_LABELS.get(raw, raw)


def _safe_float(value: Any, fallback: float) -> float:
    if isinstance(value, bool):
        return fallback
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return num if math.isfinite(num) else fallback


def _safe_int(value: Any, fallback: int) -> int:
    if isinstance(value, bool):
        return fallback
    try:
        num = int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return num


def _sanitize_sim(raw: Any) -> Dict[str, Any]:
    state = dict(DEFAULT_SIM)
    state["warned"] = []
    if isinstance(raw, dict):
        state.update(raw)
    for field in FIELDS:
        state[field] = _safe_float(state.get(field), float(DEFAULT_SIM[field]))
    for field in ("meal_tick", "mood_override_tick", "starving_since"):
        state[field] = _safe_int(state.get(field), int(DEFAULT_SIM[field]))
    for field in ("mood_override", "goal", "condition"):
        val = state.get(field)
        state[field] = "" if val is None else str(val)
    warned = state.get("warned")
    if isinstance(warned, (list, tuple, set)):
        state["warned"] = [str(w) for w in warned]
    elif isinstance(warned, str) and warned:
        state["warned"] = [warned]
    else:
        state["warned"] = []
    return state


def sim_state(npc: Dict[str, Any]) -> Dict[str, Any]:
    """This NPC's needs — seeded per individual the first time we see it.

    Starting everyone at the same numbers makes a crowd march in lockstep, so a
    brand new NPC gets a deterministic temperament derived from its id.  The
    LLM can still override any of it, and once stored the value is authoritative.
    """
    data = npc.get("state") if isinstance(npc, dict) else None
    stored = data.get("sim") if isinstance(data, dict) else None
    if isinstance(stored, dict) and stored:
        return _sanitize_sim(stored)
    key = npc.get("id") or npc.get("name") or 0 if isinstance(npc, dict) else 0
    return {
        **DEFAULT_SIM,
        "hunger": round(4.0 + hash_unit("sim", key, "hunger") * 55.0, 1),
        "fatigue": round(4.0 + hash_unit("sim", key, "fatigue") * 55.0, 1),
        "anger": round(hash_unit("sim", key, "anger") * 30.0, 1),
        "morale": round(30.0 + hash_unit("sim", key, "morale") * 55.0, 1),
        "warned": [],
    }


def derive_mood(state: Dict[str, Any], hp: int, hp_max: int, tick: int,
                override_hours: int = 12) -> str:
    """Mood is *computed* from needs, so it is consistent and free."""
    state = _sanitize_sim(state)
    if state.get("mood_override") and tick - int(state.get("mood_override_tick", -10 ** 9)) \
            < override_hours:
        return str(state["mood_override"])
    for label, test in MOOD_BY_STATE:
        if test(state, hp, hp_max):
            return label
    return "calm"


class Simulator:
    """Advances needs, thresholds, objects and relations without the LLM."""

    MAX_EVENTS = 6

    def __init__(self, store, wm, rules, logger=None):
        self.store = store
        self.wm = wm
        self.rules = rules
        self.logger = logger
        self.world_id = wm.world_id

    # ------------------------------------------------------------------ entry
    def step(self, tick: int, hours: int, px: int, py: int) -> List[dict]:
        if hours <= 0:
            return []
        events: List[dict] = []
        dt = float(hours)
        for npc in self.store.list_npcs(self.world_id):
            try:
                events.extend(self._step_npc(npc, tick, dt, px, py))
            except Exception as exc:  # noqa: BLE001 - the sim must never break a turn
                if self.logger:
                    self.logger.warning("sim failed for npc %s: %s", npc.get("name"), exc)
        self._step_objects(tick, hours)
        self._decay_relations(tick, hours)
        self.store.commit()
        return events[: self.MAX_EVENTS]

    # ------------------------------------------------------------------- npcs
    def _step_npc(self, npc: dict, tick: int, dt: float, px: int, py: int) -> List[dict]:
        out: List[dict] = []
        state = sim_state(npc)
        before = {k: float(state[k]) for k in FIELDS}
        rates = {k: max(0.0, self._num(self.rules.get(f"{k}_rate", 0.0))) for k in FIELDS}

        collapse_at = self._clamp(self.rules.get("collapse_at", 95.0), 1.0, 100.0)
        wake_at = self._clamp(self.rules.get("wake_at", 60.0), 0.0, collapse_at)
        sleep_rate = max(0.0, self._num(self.rules.get("sleep_recovery_rate", 15.0)))
        morale_up = max(0.0, self._num(self.rules.get("morale_recover_rate", 5.0)))
        eat_at = self._num(self.rules.get("eat_at", 65.0))
        starve_at = self._num(self.rules.get("starve_at", 90.0))
        alive = bool(npc.get("alive", 1))
        hp = int(npc["hp"])
        start_sleeping = str(state.get("condition") or "") == COND_SLEEPING

        # --- fatigue: climbs while awake, recovers while asleep.  Closed-form
        #     piecewise integration so a 240h jump costs the same as a 1h one.
        fatigue, end_sleeping = self._integrate_fatigue(
            before["fatigue"], dt, start_sleeping, rates["fatigue"],
            sleep_rate, collapse_at, wake_at)
        state["fatigue"] = fatigue

        # --- hunger: linear climb with meal events at interpolated crossings
        hunger, starving_hours, meal_morale = self._integrate_hunger(
            npc, state, before["hunger"], dt, tick, px, py, rates["hunger"],
            eat_at, starve_at, out)
        state["hunger"] = hunger

        # --- morale: drops only under real stress, otherwise slowly recovers
        stressed = hunger >= MORALE_STRESS_HUNGER or fatigue >= MORALE_STRESS_FATIGUE
        if stressed:
            morale = before["morale"] - rates["morale"] * dt / 24.0
        else:
            morale = before["morale"] + morale_up * dt / 24.0
        state["morale"] = max(0.0, min(100.0, morale + meal_morale))
        state["anger"] = max(0.0, before["anger"] - rates["anger"] * dt / 24.0)

        # --- the LLM's fantasy intervention point, per NPC, per step ----------
        hooked = self.rules.call("sim_npc", {
            "name": npc["name"], "role": npc.get("role", ""), "race": npc.get("race", ""),
            "hunger": state["hunger"], "fatigue": state["fatigue"],
            "anger": state["anger"], "morale": state["morale"],
            "hp": npc["hp"], "hp_max": npc["hp_max"], "tick": tick,
        }, default=None)
        if isinstance(hooked, dict):
            for key in FIELDS:
                if isinstance(hooked.get(key), (int, float)):
                    state[key] = max(0.0, min(100.0, float(hooked[key])))
            # hook mood stays verbatim: it is model-authored flavour, not enum
            mood_override = str(hooked.get("mood", "")).strip()[:16]
            if mood_override and mood_override.lower() not in EMPTY_VALUES:
                state["mood_override"] = mood_override
                state["mood_override_tick"] = tick
            if hooked.get("note"):
                out.append(self._fact(tick, npc, "sim", "hp_changed", note=str(hooked["note"])[:160]))
            if hooked.get("goal"):
                state["goal"] = str(hooked["goal"])[:40]

        state["fatigue"] = max(0.0, min(100.0, float(state["fatigue"])))
        state["hunger"] = max(0.0, min(100.0, float(state["hunger"])))
        fatigue = state["fatigue"]
        patch: Dict[str, Any] = {}
        status_text = ""

        # --- sleep transitions: one `collapsed` per episode, one `recovered`
        final_sleeping = bool(end_sleeping)
        if fatigue >= collapse_at:
            final_sleeping = True
        elif fatigue < wake_at:
            final_sleeping = False
        if not alive:
            final_sleeping = start_sleeping
        if alive:
            if final_sleeping and not start_sleeping:
                state["condition"] = COND_SLEEPING
                status_text = "力竭昏倒，昏睡不醒"
                out.append(self._fact(tick, npc, "sim", "collapsed", cause="fatigue"))
            elif start_sleeping and not final_sleeping:
                if state.get("condition") == COND_SLEEPING:
                    state["condition"] = ""
                status_text = "从昏睡中苏醒，身体虚弱"
                out.append(self._fact(tick, npc, "sim", "recovered", cause="rest"))
            elif not final_sleeping and state.get("condition") == COND_SLEEPING:
                state["condition"] = ""

        # --- starvation: HP loss only for the time spent above starve_at
        if starving_hours > 0:
            if int(state.get("starving_since", -1)) < 0:
                state["starving_since"] = tick
            if alive:
                loss = int(self._num(self.rules.get("starve_hp_loss", 1.0)) * starving_hours / 6.0)
                if loss > 0:
                    hp = max(0, hp - loss)
                    patch["hp"] = hp
                    if hp == 0:
                        patch["alive"] = 0
                        patch["status"] = "死亡"
                        alive = False
                        out.append(self._fact(tick, npc, "death", "died", cause="starvation"))
        else:
            state["starving_since"] = -1

        # --- violence: anger + a distrusted neighbour -------------------------
        if (alive and state["anger"] >= float(self.rules.get("anger_attack_at", 70.0))
                and (abs(npc["x"] - px) + abs(npc["y"] - py)) <= 1):
            if not npc.get("hostile"):
                patch["hostile"] = 1
                state["condition"] = COND_ENRAGED
                # grudge_tick starts the hostility cooldown clock; without it
                # a freshly enraged NPC could calm down immediately
                state["grudge_tick"] = tick
                out.append(self._fact(tick, npc, "conflict", "turned_hostile", cause="anger"))

        # --- hostility cools down: anger decays, and an NPC that has calmed
        #     down (or been healed) stops treating the player as an enemy
        if npc.get("hostile") and alive:
            grudge_age = tick - int(state.get("grudge_tick", -10 ** 9))
            if state["anger"] <= 20.0 and hp >= max(1, int(npc["hp_max"]) // 2) \
                    and grudge_age >= int(self.rules.get("hostility_cool_hours", 168)):
                patch["hostile"] = 0
                state["grudge_tick"] = -10 ** 9
                out.append(self._fact(tick, npc, "sim", "calmed_down"))
            elif state["anger"] < 45.0 and grudge_age >= 24 * 30:
                patch["hostile"] = 0
                out.append(self._fact(tick, npc, "sim", "grudge_faded"))
            if state.get("condition") == COND_ENRAGED:
                state["condition"] = ""

        # --- despair: warn once per episode, reset when morale recovers ------
        warned = list(state.get("warned") or [])
        if alive and state["morale"] <= 15.0:
            if "demoralized" not in warned:
                warned.append("demoralized")
                out.append(self._fact(tick, npc, "sim", "demoralized", morale=state["morale"]))
        elif state["morale"] > 30.0 and "demoralized" in warned:
            warned = [w for w in warned if w != "demoralized"]
        state["warned"] = warned

        # --- write back -------------------------------------------------------
        mood = derive_mood(state, hp, int(npc["hp_max"]), tick,
                           int(self.rules.get("mood_override_hours", 12)))
        if mood != npc.get("mood") or patch:
            patch["mood"] = mood
            patch["updated_tick"] = tick
        if state.get("goal"):
            state["condition"] = state.get("condition", "")
        new_state = dict(npc.get("state") or {})
        new_state["sim"] = state
        if status_text:
            patch["status"] = status_text
            new_state["last"] = status_text
        patch["state"] = new_state
        if patch:
            self.store.update_npc(npc["id"], **patch)
        return out

    @staticmethod
    def _num(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0

    @classmethod
    def _clamp(cls, value: Any, lo: float, hi: float) -> float:
        return max(lo, min(hi, cls._num(value)))

    @staticmethod
    def _starving_hours(t0: float, h0: float, t1: float, h1: float, threshold: float) -> float:
        """Hours of [t0, t1] spent at or above the starving threshold."""
        span = t1 - t0
        if span <= 0:
            return 0.0
        if h0 >= threshold and h1 >= threshold:
            return span
        if h0 <= threshold and h1 <= threshold:
            return 0.0
        if h1 > h0:
            return span * (h1 - threshold) / (h1 - h0)
        return span * (h0 - threshold) / (h0 - h1)

    def _integrate_fatigue(self, start: float, dt: float, sleeping: bool,
                           rate_day: float, sleep_rate_day: float,
                           collapse_at: float, wake_at: float):
        """Exact piecewise fatigue evolution: climb awake, recover asleep."""
        f = max(0.0, min(100.0, float(start)))
        t = 0.0
        asleep = bool(sleeping)
        awake = max(0.0, float(rate_day)) / 24.0
        rest = max(0.0, float(sleep_rate_day)) / 24.0
        for _ in range(4000):
            if t >= dt - 1e-9:
                break
            if asleep:
                if f <= wake_at:
                    asleep = False
                    continue
                if rest <= 0:
                    break
                need = (f - wake_at) / rest
                if need <= dt - t + 1e-9:
                    t += need
                    f = wake_at
                    asleep = False
                else:
                    f -= rest * (dt - t)
                    t = dt
                    break
            else:
                if f >= collapse_at:
                    asleep = True
                    continue
                if awake <= 0:
                    break
                need = (collapse_at - f) / awake
                if need <= dt - t + 1e-9:
                    t += need
                    f = collapse_at
                    asleep = True
                else:
                    f += awake * (dt - t)
                    t = dt
                    break
        return max(0.0, min(100.0, f)), asleep

    def _integrate_hunger(self, npc: dict, state: Dict[str, Any], start: float,
                          dt: float, tick: int, px: int, py: int, rate_day: float,
                          eat_at: float, starve_at: float, out: List[dict]):
        """Linear hunger climb with meal events at the interpolated crossings.

        ``eat_at >= 100`` disables eating entirely (used by starvation tests and
        by worlds that rule hunger away).  When a meal attempt only *moves* the
        NPC closer (one tile per hour), the loop keeps trying; when there is
        nothing to eat, hunger simply keeps climbing.
        """
        start_tick = tick - dt
        per_hour = max(0.0, float(rate_day)) / 24.0
        h = max(0.0, min(100.0, float(start)))
        t = 0.0
        starving = 0.0
        morale_bonus = 0.0
        can_eat = bool(npc.get("alive", 1)) and eat_at < 100.0 and per_hour > 0
        guard = 0
        while can_eat and guard < 200:
            guard += 1
            if h < eat_at:
                need = (eat_at - h) / per_hour
                if t + need > dt + 1e-9:
                    break
                t_new = t + need
                starving += self._starving_hours(t, h, t_new, eat_at, starve_at)
                t, h = t_new, eat_at
            meal_tick = int(round(start_tick + t))
            old_pos = (int(npc["x"]), int(npc["y"]))
            res = self._try_eat(npc, state, meal_tick, px, py)
            if res:
                relief = float(res.get("relief", 0.0))
                h = max(0.0, h - relief)
                morale_bonus += float(res.get("morale", 0.0))
                if res.get("fact"):
                    out.append(res["fact"])
                continue
            moved = (int(npc["x"]), int(npc["y"])) != old_pos
            if moved and t + 1.0 <= dt + 1e-9:
                t_new = t + 1.0
                h_new = min(100.0, h + per_hour)
                starving += self._starving_hours(t, h, t_new, h_new, starve_at)
                t, h = t_new, h_new
                continue
            # nothing reachable to eat: no relief, hunger keeps climbing
            break
        final = min(100.0, h + per_hour * max(0.0, dt - t))
        starving += self._starving_hours(t, h, dt, final, starve_at)
        return final, starving, morale_bonus

    def _can_npc_step(self, npc: dict, nx: int, ny: int) -> bool:
        from .terrain import is_solid
        tile = self.store.get_tile(self.world_id, nx, ny)
        if tile is None:
            return False
        terrain = str(tile.get("terrain") or "grass")
        base = not is_solid(terrain)
        if self.rules is not None:
            base = self.rules.is_terrain_passable(terrain, base)
        if not base:
            return False
        for obj in self.store.objects_at(self.world_id, nx, ny):
            if obj.get("solid"):
                return False
        for other in self.store.npcs_at(self.world_id, nx, ny):
            if other["id"] != npc.get("id"):
                return False
        return True

    def _step_toward_food(self, npc: dict, target: dict, tick: int,
                          px: int, py: int) -> Optional[tuple]:
        """Move at most one tile toward food without stepping on anything solid."""
        cx, cy = int(npc["x"]), int(npc["y"])
        tx, ty = int(target["x"]), int(target["y"])
        cur_d = abs(tx - cx) + abs(ty - cy)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                d = abs(tx - nx) + abs(ty - ny)
                if d < 1:
                    continue                      # never stand on the food tile
                if d > cur_d:
                    continue                      # sidestep only: never drift away
                if (nx, ny) == (px, py):
                    continue                      # never stand on the player
                if not self._can_npc_step(npc, nx, ny):
                    continue
                key = (0 if d < cur_d else 1, abs(dx) + abs(dy), d)
                if best is None or key < best[0]:
                    best = (key, nx, ny)
        if best is None:
            return None
        _, nx, ny = best
        npc["x"], npc["y"] = nx, ny
        self.store.update_npc(npc["id"], x=nx, y=ny, updated_tick=tick)
        return nx, ny

    def _try_eat(self, npc: dict, state: Dict[str, Any], tick: int,
                 px: int, py: int) -> Optional[dict]:
        """Eat the nearest food, or forage from plants / wild terrain.

        Returns ``{"relief", "morale", "fact"}`` or None.  The NPC stops on a
        neighbouring tile instead of standing on top of the food, and never
        walks through solid terrain, solid objects, the player or another NPC.
        """
        foods = [o for o in self.store.objects_near(self.world_id, npc["x"], npc["y"], 4, limit=12)
                 if o.get("kind") in FOOD_KINDS]
        if foods:
            target = min(foods, key=lambda o: abs(o["x"] - npc["x"]) + abs(o["y"] - npc["y"]))
            dist = abs(target["x"] - npc["x"]) + abs(target["y"] - npc["y"])
            if dist > 1:
                if self._step_toward_food(npc, target, tick, px, py) is None:
                    return None
                dist = abs(target["x"] - npc["x"]) + abs(target["y"] - npc["y"])
                if dist > 1:
                    return None
            state["meal_tick"] = tick
            self.store.destroy_object(target["id"], tick=tick, desc="被吃剩下的残渣。")
            fact = self._fact(tick, npc, "sim", "ate",
                              target=target["name"], target_id=target["id"])
            return {"relief": FOOD_RELIEF, "morale": 10.0, "fact": fact}
        return self._forage(npc, state, tick)

    def _forage(self, npc: dict, state: Dict[str, Any], tick: int) -> Optional[dict]:
        """Deterministic fallback: nobody should starve in a field of grass."""
        rate = max(0.0, self._num(self.rules.get("forage_rate", 1.0)))
        if rate <= 0:
            return None
        radius = int(self._clamp(self.rules.get("forage_radius", 5), 0, 12))
        plants = [o for o in self.store.objects_near(self.world_id, npc["x"], npc["y"],
                                                     radius, limit=16)
                  if o.get("kind") in PLANT_KINDS]
        if plants:
            target = min(plants, key=lambda o: abs(o["x"] - npc["x"]) + abs(o["y"] - npc["y"]))
            relief = FORAGE_PLANT_RELIEF * rate
            if relief <= 0:
                return None
            state["meal_tick"] = tick
            fact = self._fact(tick, npc, "sim", "foraged",
                              target=target["name"], target_id=target["id"])
            return {"relief": relief, "morale": 2.0, "fact": fact}
        tile = self.store.get_tile(self.world_id, int(npc["x"]), int(npc["y"])) or {}
        terrain = str(tile.get("terrain") or "")
        if terrain in FORAGE_TERRAIN:
            relief = FORAGE_TERRAIN_RELIEF * rate
            if relief <= 0:
                return None
            state["meal_tick"] = tick
            fact = self._fact(tick, npc, "sim", "foraged", terrain=terrain)
            return {"relief": relief, "morale": 1.0, "fact": fact}
        return None

    # ---------------------------------------------------------------- objects
    def _step_objects(self, tick: int, hours: int) -> None:
        burnout = float(self.rules.get("fire_burnout_hours", 48.0))
        spoil = float(self.rules.get("food_spoil_hours", 72.0))
        # Only fires/food can decay; query exactly those instead of taking the
        # first N objects (with >N items, later fires/food never rotted).
        kinds = sorted(set(FIRE_KINDS) | set(SPOIL_KINDS))
        for obj in self.store.list_objects(self.world_id, limit=None, kinds=kinds):
            # NB: created_tick may legitimately be 0 — `or tick` would silently
            # turn "created at the start of the world" into "created just now"
            created = obj.get("created_tick")
            age = tick - (tick if created is None else int(created))
            if obj.get("kind") in FIRE_KINDS and age >= burnout:
                self.store.destroy_object(obj["id"], tick=tick)
                self.store.add_event(self.world_id, tick, 3, None, obj["x"], obj["y"],
                                     "decay", "", {"action": "burned_out", "actor": obj["name"],
                                                   "actor_id": obj["id"]}, source="engine")
            elif obj.get("kind") in SPOIL_KINDS and age >= spoil:
                self.store.update_object(obj["id"], kind="rot", updated_tick=tick)
                self.store.add_event(self.world_id, tick, 3, None, obj["x"], obj["y"],
                                     "decay", "", {"action": "spoiled", "actor": obj["name"],
                                                   "actor_id": obj["id"]}, source="engine")

    def _decay_relations(self, tick: int, hours: int) -> None:
        """Feelings fade: closed-form, one step per whole week since last touch."""
        per_week = float(self.rules.get("relation_decay", 1.0))
        if per_week <= 0:
            return
        week = 24 * 7
        for rel in self.store.list_relations(self.world_id, limit=None, nonzero_only=True):
            value = int(rel["value"])
            if value == 0:
                continue
            last = int(rel.get("updated_tick") or 0)
            weeks = (tick - last) // week
            if weeks < 1:
                continue
            step = 1 if value > 0 else -1
            new_value = value - step * min(abs(value), int(per_week * weeks))
            self.store.conn.execute(
                "UPDATE relations SET value=?, updated_tick=? WHERE id=?",
                (new_value, tick, rel["id"]))

    # ----------------------------------------------------------------- helper
    def _fact(self, tick: int, npc: dict, kind: str, action: str, **fields) -> dict:
        """Emit a structured fact.  No prose: the model narrates it later."""
        data = {"action": action, "actor": npc["name"], "actor_id": npc["id"], **fields}
        eid = self.store.add_event(self.world_id, tick, 3, npc.get("node_id"),
                                   npc["x"], npc["y"], kind, "", data, source="engine")
        return {"id": eid, "tick": tick, "lod": 3, "kind": kind, "summary": "",
                "data": data, "x": npc["x"], "y": npc["y"],
                "node_id": npc.get("node_id"), "sim": True, "source": "engine"}


def sim_digest(npc: dict, tick: int) -> str:
    """Compact numeric view the LLM narrates from."""
    s = sim_state(npc)
    cond = condition_label(s.get("condition"))
    mood = mood_label(derive_mood(s, int(npc.get("hp") or 0),
                                  int(npc.get("hp_max") or 1), tick))
    return (f"饥饿{s['hunger']:.0f} 疲惫{s['fatigue']:.0f} 愤怒{s['anger']:.0f} "
            f"士气{s['morale']:.0f} 心情{mood}" + (f" 处境{cond}" if cond else ""))
