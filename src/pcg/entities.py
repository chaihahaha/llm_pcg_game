"""Player, movement and combat — deliberately plain Python.

The LLM is *not* in the loop for these; only combat flavour text goes to it.
This keeps latency and cost low while the model focuses on world content.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .db import Store
from .rng import hash_int, hash_unit
from .terrain import is_solid

_DIRS = {
    "n": (0, -1), "north": (0, -1), "北": (0, -1), "w": (0, -1), "up": (0, -1),
    "s": (0, 1), "south": (0, 1), "南": (0, 1), "down": (0, 1),
    "a": (-1, 0), "west": (-1, 0), "西": (-1, 0), "left": (-1, 0),
    "d": (1, 0), "e": (1, 0), "east": (1, 0), "东": (1, 0), "right": (1, 0),
    "ne": (1, -1), "nw": (-1, -1), "se": (1, 1), "sw": (-1, 1),
}


def normalize_inventory(value: Any) -> Dict[str, int]:
    """Tolerate corrupted or legacy inventory data in old save files."""
    if not isinstance(value, dict):
        return {}
    out: Dict[str, int] = {}
    for key, raw in value.items():
        if not isinstance(key, str):
            key = str(key)
        if isinstance(raw, bool):
            continue
        try:
            qty = int(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if qty > 0:
            out[key[:80]] = min(qty, 10 ** 9)
    return out


# The UI tracks money as a single ``player.gold`` counter (header: 金币 N).
# Period-flavoured money words from the model all belong to that same wallet;
# storing them as ordinary bag items left the counter at 0.
CURRENCY_ALIASES = {
    "金币": "金币", "金钱": "金币", "硬币": "金币", "钱币": "金币", "货币": "金币",
    "铜钱": "金币", "铜板": "金币", "银两": "金币", "银子": "金币", "银币": "金币",
}


def currency_name(item: Any) -> str:
    """Canonical wallet label for a pure currency name, else ''."""
    return CURRENCY_ALIASES.get(str(item or "").strip(), "")


class Player:
    def __init__(self, store: Store, world_id: int, rules=None):
        self.store = store
        self.world_id = world_id
        self.rules = rules
        row = store.get_player(world_id)
        if row is None:
            raise RuntimeError("player row missing")
        self.data = row
        self._absorb_legacy_currency()

    def _absorb_legacy_currency(self) -> None:
        """Migrate currency items saved into inventory by old grant bugs."""
        state = self.data.get("state")
        if not isinstance(state, dict):
            return
        inv = normalize_inventory(state.get("inventory"))
        moved = sum(v for k, v in inv.items() if currency_name(k))
        if moved <= 0:
            return
        new_inv = {k: v for k, v in inv.items() if not currency_name(k)}
        new_state = dict(state)
        if new_inv:
            new_state["inventory"] = new_inv
        else:
            new_state.pop("inventory", None)
        gold = min(10 ** 9, int(self.data.get("gold") or 0) + moved)
        self.store.update_player(self.world_id, gold=gold, state=new_state)
        self.store.commit()
        self.refresh()

    # -- convenience accessors
    @property
    def x(self) -> int:
        return int(self.data["x"])

    @property
    def y(self) -> int:
        return int(self.data["y"])

    @property
    def hp(self) -> int:
        return int(self.data["hp"])

    @property
    def alive(self) -> bool:
        return self.hp > 0

    def refresh(self) -> None:
        self.data = self.store.get_player(self.world_id) or self.data

    def _write(self, **fields) -> None:
        self.store.update_player(self.world_id, **fields)
        self.refresh()

    # -- actions
    def move_to(self, x: int, y: int) -> Tuple[bool, str]:
        if not self.alive:
            return False, "你已经倒下了。"
        ok, reason = can_enter(self.store, self.world_id, x, y, self.rules)
        if not ok:
            return False, reason
        self._write(x=x, y=y)
        return True, ""

    def move(self, direction: str) -> Tuple[bool, str]:
        delta = _DIRS.get(direction.lower())
        if delta is None:
            return False, f"未知方向：{direction}"
        return self.move_to(self.x + delta[0], self.y + delta[1])

    def damage(self, amount: int) -> None:
        self._write(hp=max(0, self.hp - max(0, int(amount))))

    def heal(self, amount: int) -> None:
        self._write(hp=min(int(self.data["hp_max"]), self.hp + max(0, int(amount))))

    @property
    def inventory(self) -> Dict[str, int]:
        state = self.data.get("state")
        if not isinstance(state, dict):
            return {}
        return normalize_inventory(state.get("inventory"))

    def gain_xp(self, amount: int) -> List[str]:
        msgs: List[str] = []
        xp = int(self.data["xp"]) + int(amount)
        level = int(self.data["level"])
        while xp >= level * 20:
            xp -= level * 20
            level += 1
            self.store.conn.execute(
                "UPDATE player SET hp_max=hp_max+5, atk=atk+1, hp=hp_max, level=?, xp=? WHERE world_id=?",
                (level, xp, self.world_id),
            )
            msgs.append(f"你升到了 {level} 级！")
        self.store.update_player(self.world_id, xp=xp, level=level)
        self.refresh()
        return msgs


# --------------------------------------------------------------------- queries

def can_enter(store: Store, world_id: int, x: int, y: int, rules=None) -> Tuple[bool, str]:
    """May the player step onto (x, y)?

    ``rules`` (a :class:`pcg.rules.RuntimeRules`) lets the world's own laws —
    and any patch the model installed — rewrite the answer.
    """
    tile = store.get_tile(world_id, x, y)
    objs = store.objects_at(world_id, x, y) if tile is not None else []

    if tile is not None:
        terrain = str(tile.get("terrain") or "grass")
        terrain_block: Optional[str] = None
        object_block: Optional[str] = None
        if is_solid(terrain):
            terrain_block = f"{tile.get('name') or terrain} 挡住了去路。"
        for obj in objs:
            if obj.get("solid"):
                object_block = f"{obj['name']} 挡住了去路。"
                break
        if rules is not None:
            passable = rules.is_terrain_passable(terrain, not is_solid(terrain))
            hook = rules.call("can_enter", {
                "terrain": terrain, "x": x, "y": y,
                "base_blocked": terrain_block is not None or object_block is not None,
                "has_object": bool(objs), "name": tile.get("name") or "",
            }, default=None)
            if hook is True:
                terrain_block = None          # the world's laws now allow it
                object_block = None
            elif hook is False:
                return False, f"某种力量阻止你进入{terrain}。"
            elif hook is None:
                if passable:
                    terrain_block = None      # terrain was made passable by a rule
                elif terrain_block is None:
                    # extra_solid_terrain (or another law) blocked an otherwise
                    # passable tile; a solid object on top still blocks too
                    terrain_block = f"某种力量阻止你进入{terrain}。"
        blocked_reason = object_block or terrain_block
        if blocked_reason:
            return False, blocked_reason

    npcs = store.npcs_at(world_id, x, y)
    if npcs:
        names = "、".join(n["name"] for n in npcs[:2])
        return False, f"{names} 在那里，先交谈或攻击（talk / attack）。"
    return True, ""


def record_aggression(store: Store, world_id: int, attacker: str, npc: dict, damage: int,
                      tick: int) -> None:
    """Being hurt is a *fact about the world*, not just a number on a bar.

    Without this, combat and conversation were disconnected: you could stab
    someone and they would happily chat on the next line.  Getting hit now
    raises anger, lowers morale, turns the NPC hostile, writes a grudge into its
    long-term memory and marks the relationship as blood-feud — all of which the
    simulation, the dialogue prompt and future evolution steps then read.
    """
    from .sim import sim_state

    state = dict(npc.get("state") or {})
    sim = sim_state(npc)
    sim["anger"] = min(100.0, float(sim.get("anger", 0.0)) + 35.0)
    sim["morale"] = max(0.0, float(sim.get("morale", 50.0)) - 10.0)
    sim["grudge_tick"] = tick
    state["sim"] = sim
    state["last"] = {"action": "attacked", "by": attacker, "damage": damage}
    patch: dict = {"hostile": 1, "state": state, "updated_tick": tick}
    if not npc.get("alive", 1):
        patch["alive"] = 0
    store.update_npc(npc["id"], **patch)
    store.add_memory(world_id, npc["id"], tick, "grudge",
                     f"action=attacked attacker={attacker} damage={damage}", about=attacker)
    store.upsert_relation(world_id, "npc", npc["name"], "player", attacker,
                          kind="死敌", value=-5, note=f"被{attacker}砍伤", tick=tick)
    store.prune_memories(npc["id"], keep=24)
    store.commit()


# canonical English conditions are stored by the sim; Chinese ones are legacy
# saves / model-authored statuses and stay blocked for compatibility
_TALK_BLOCKED = {
    "sleeping", "unconscious", "fainted", "coma", "collapsed", "dead",
    "昏睡", "昏迷", "重伤昏迷", "死亡", "已逝", "被缚", "被俘",
}


def can_talk(store: Store, world_id: int, npc: dict) -> Tuple[bool, str]:
    """May this NPC hold a conversation right now?  Returns (ok, reason-code)."""
    from .sim import sim_state

    if not npc.get("alive", 1) or int(npc.get("hp", 0)) <= 0:
        return False, "dead"
    sim = sim_state(npc)
    if str(sim.get("condition") or "") in _TALK_BLOCKED or str(npc.get("status") or "") in _TALK_BLOCKED:
        return False, "unconscious"
    if npc.get("hostile") and (int(npc["hp"]) < int(npc["hp_max"]) or float(sim.get("anger", 0)) >= 60):
        return False, "hostile"
    return True, ""


def match_npc_name(store: Store, world_id: int, token: str) -> Tuple[Optional[str], List[str]]:
    """Resolve a shorthand to a full NPC name.

    Players type `talk 盲` for 盲眼祭司 塞拉斯.  Exact matches win; otherwise a
    unique prefix/substring wins; an ambiguous token returns the candidates so
    the caller can ask which one was meant instead of guessing.
    """
    token = (token or "").strip()
    if not token:
        return None, []
    names = [n["name"] for n in store.list_npcs(world_id, alive_only=False)]
    if token in names:
        return token, []
    partial = [n for n in names if n.startswith(token) or token in n or n.endswith(token)]
    if len(partial) == 1:
        return partial[0], []
    if len(partial) > 1:
        return None, partial
    by_initial = [n for n in names if n and n[0] == token[0]]
    if len(by_initial) == 1:
        return by_initial[0], []
    return None, by_initial


def find_npc(store: Store, world_id: int, name: str, x: int, y: int, radius: int = 2,
             include_dead: bool = True) -> Optional[dict]:
    """Locate a target for talk/attack.

    Dead NPCs are included on purpose: "there is nobody here" is a lie when the
    corpse of the person you named is lying at your feet, and it hides the real
    reason (they are dead) from the player.
    """
    reachable = lambda n: abs(n["x"] - x) + abs(n["y"] - y) <= radius  # noqa: E731

    if name:
        npc = store.find_npc_by_name(world_id, name)
        if npc and reachable(npc):
            return npc
        if include_dead:
            for n in store.list_npcs(world_id, alive_only=False):
                if n["name"] == name and reachable(n):
                    return n
        # A named target that exists but is out of reach must NOT be returned:
        # letting the caller act at any distance made "talk <name>" global and
        # made the distance message unreachable.
        if npc is not None or any(n["name"] == name
                                  for n in store.list_npcs(world_id, alive_only=False)):
            return None
    # no name given: prefer a living neighbour, only fall back to a body
    here = store.npcs_at(world_id, x, y)
    if here:
        return here[0]
    near = store.npcs_near(world_id, x, y, radius)
    if near:
        return near[0]
    if include_dead:
        bodies = store.npcs_at(world_id, x, y, alive_only=False)
        if bodies:
            return bodies[0]
        near_bodies = store.npcs_near(world_id, x, y, radius, alive_only=False)
        if near_bodies:
            return near_bodies[0]
    return None


def witness_violence(store: Store, world_id: int, killer: str, victim: dict, tick: int,
                     radius: int = 6) -> list:
    """Bystanders react to a killing — societies should not ignore murder.

    Deterministic and relation-driven: someone who liked the victim turns
    hostile; someone who disliked them is quietly pleased; strangers just
    remember it and grow warier.
    """
    from .sim import sim_state

    reactions: list = []
    for other in store.npcs_near(world_id, victim["x"], victim["y"], radius, limit=8):
        if other["id"] == victim["id"]:
            continue
        rel = [r for r in store.relations_for(world_id, "npc", other["name"], limit=8)
               if r["other_kind"] == "npc" and r["other_name"] == victim["name"]]
        value = int(rel[0]["value"]) if rel else 0
        state = dict(other.get("state") or {})
        sim = sim_state(other)
        patch = {}
        if value > 0:
            sim["anger"] = min(100.0, float(sim.get("anger", 0)) + 30.0)
            sim["morale"] = max(0.0, float(sim.get("morale", 50)) - 10.0)
            patch["hostile"] = 1
            note = {"action": "witnessed_kill", "killer": killer, "victim": victim["name"],
                    "stance": "hostile"}
            text = (f"action=witnessed_kill killer={killer} victim={victim['name']} "
                    f"relation=friend")
            reactions.append({"actor": other["name"], "action": "turned_hostile",
                              "cause": "witnessed_kill", "victim": victim["name"]})
        elif value < 0:
            sim["morale"] = min(100.0, float(sim.get("morale", 50)) + 8.0)
            note = {"action": "witnessed_kill", "killer": killer, "victim": victim["name"],
                    "stance": "pleased"}
            text = (f"action=witnessed_kill killer={killer} victim={victim['name']} "
                    f"relation=rival")
            reactions.append({"actor": other["name"], "action": "morale_gain",
                              "cause": "rival_died", "victim": victim["name"]})
        else:
            sim["anger"] = min(100.0, float(sim.get("anger", 0)) + 10.0)
            note = {"action": "witnessed_kill", "killer": killer, "victim": victim["name"],
                    "stance": "wary"}
            text = (f"action=witnessed_kill killer={killer} victim={victim['name']} "
                    f"relation=stranger")
            reactions.append({"actor": other["name"], "action": "wary",
                              "cause": "witnessed_kill", "victim": victim["name"]})
        state["sim"] = sim
        state["last"] = note
        patch["state"] = state
        patch["updated_tick"] = tick
        store.update_npc(other["id"], **patch)
        store.add_memory(world_id, other["id"], tick, "fact", text, about=killer)
        store.prune_memories(other["id"], keep=24)
        store.add_event(world_id, tick, 3, other.get("node_id"), other["x"], other["y"],
                        "conflict", "", {"action": "witnessed_kill", "actor": other["name"],
                                         "actor_id": other["id"], "killer": killer,
                                         "victim": victim["name"]}, source="engine")
    store.commit()
    return reactions


# ---------------------------------------------------------------------- combat

def _roll(seed_key, lo: int, hi: int) -> int:
    return lo + hash_int(*seed_key, mod=(hi - lo + 1))


def attack(store: Store, world_id: int, player: Player, npc: dict, tick: int,
           rules=None) -> Dict[str, Any]:
    """One player attack + one retaliation.  Pure Python, deterministic."""
    if not npc or not npc.get("alive", 1):
        return {"ok": False, "log": ["目标已经倒下。"]}

    seed_key = ("atk", world_id, npc["id"], tick, player.hp)
    log: List[str] = []
    dmg = max(1, int(player.data["atk"]) + _roll(seed_key + ("p",), 0, 3) - int(npc["def"]))
    if rules is not None:
        base = max(1, int(round(dmg * float(rules.get("damage_multiplier", 1.0)))))
        hooked = rules.call("damage", {
            "attacker": player.data.get("name", "你"), "defender": npc["name"],
            "base": base, "npc_role": npc.get("role", ""), "npc_race": npc.get("race", ""),
        }, default=None)
        try:
            dmg = max(1, int(hooked)) if hooked is not None else base
        except (TypeError, ValueError, OverflowError):
            dmg = base
    npc_hp = int(npc["hp"]) - dmg
    log.append(f"你击中 {npc['name']}，造成 {dmg} 点伤害。")
    killed = npc_hp <= 0
    if killed:
        store.update_npc(npc["id"], hp=0, alive=0, updated_tick=tick)
        store.add_memory(world_id, npc["id"], tick, "grudge",
                         f"action=killed_me killer={player.data.get('name','旅人')}",
                         about=player.data.get("name", ""))
        log.append(f"{npc['name']} 倒下了。")
        xp = 5 + hash_int("xp", npc["id"], mod=8)
        log.extend(player.gain_xp(xp))
        gold = hash_int("gold", npc["id"], mod=12)
        if gold:
            store.update_player(world_id, gold=int(player.data["gold"]) + gold)
            player.refresh()
            log.append(f"你搜到了 {gold} 枚硬币。")
        store.add_event(world_id, tick, 3, npc.get("node_id"), npc["x"], npc["y"], "combat", "",
                        {"action": "killed", "killer": player.data.get("name", "旅人"),
                         "victim": npc["name"], "victim_id": npc["id"]}, source="engine")
        for r in witness_violence(store, world_id, player.data.get("name", "你"), npc, tick):
            # mechanical feedback only; the model narrates the history later
            log.append(f"※ {r['actor']}：{r['action']}（{r['cause']}）")
    else:
        store.update_npc(npc["id"], hp=npc_hp, updated_tick=tick)
        record_aggression(store, world_id, player.data.get("name", "你"), npc, dmg, tick)
        if hash_unit(seed_key + ("ret",)) < 0.75:
            back = max(1, int(npc["atk"]) + _roll(seed_key + ("n",), 0, 2) - int(player.data["def"]))
            player.damage(back)
            log.append(f"{npc['name']} 反击，你受到 {back} 点伤害。（HP {player.hp}/{player.data['hp_max']}）")
        else:
            log.append(f"{npc['name']} 没能打中你。")
    store.commit()
    return {"ok": True, "killed": killed, "log": log,
            "result": "击杀" if killed else f"造成{dmg}伤害"}


def npc_turn(store: Store, world_id: int, npc: dict, player_x: int, player_y: int, tick: int) -> List[str]:
    """Extremely small NPC AI: hostile NPCs adjacent to the player attack once."""
    log: List[str] = []
    if not npc.get("alive", 1) or not npc.get("hostile"):
        return log
    dist = abs(npc["x"] - player_x) + abs(npc["y"] - player_y)
    if dist <= 1:
        player = store.get_player(world_id)
        if player and player["hp"] > 0:
            dmg = max(1, int(npc["atk"]) - int(player["def"]))
            store.update_player(world_id, hp=max(0, int(player["hp"]) - dmg))
            log.append(f"{npc['name']} 扑了上来，你受到 {dmg} 点伤害。")
    store.commit()
    return log
