"""Interpreter for LLM-authored action programs.

The model never gets to run arbitrary Python against world state.  Instead it
composes a small, whitelisted effect language, and *this* module is the only
thing that touches the database.  Every effect is bounded (coordinates must be
next to the player, terrain comes from the fixed vocabulary, numbers are
clamped), so a hallucinated or over-ambitious action degrades into "nothing
happened" instead of corrupting the world.

Effects that change the *program* rather than the world (``rule``, ``hook``,
``learn``) are delegated to :mod:`pcg.rules` and the action registry.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .entities import normalize_inventory
from .terrain import is_solid, normalize, normalize_kind

MAX_REACH = 3          # Chebyshev distance from the player for world edits
MAX_EFFECTS = 12

_OBJECT_SOLID = {"rock": 1, "ruin": 1, "building": 1, "tree": 1, "ore": 1, "altar": 1}
_GENERIC_ABOUT = {"玩家", "旅人", "你", "自己", "我", "此地", "这里", "世界", "众人",
                  "所有人", "村子", "村庄", "城镇", "这片土地", "附近", "周围"}


def _record_failure(ctx: EffectContext, msg: str) -> None:
    rules = getattr(ctx, "rules", None)
    if rules is not None and hasattr(rules, "record_failure"):
        try:
            rules.record_failure(msg)
        except Exception:  # noqa: BLE001 - failure logging must never break a turn
            pass


def _npc_any(store, wid: int, name: str) -> Optional[dict]:
    """Any NPC row with this name (alive or dead), or None."""
    if not name:
        return None
    row = store.conn.execute(
        "SELECT * FROM npcs WHERE world_id=? AND name=? ORDER BY alive DESC, id LIMIT 1",
        (wid, name),
    ).fetchone()
    if row is None:
        return None
    return store._npc(row) if hasattr(store, "_npc") else dict(row)


def _about_exists(store, wid: int, about: str) -> bool:
    about = str(about or "").strip()
    if not about or about in _GENERIC_ABOUT:
        return True
    names = set()
    for row in store.conn.execute("SELECT name FROM npcs WHERE world_id=?", (wid,)).fetchall():
        names.add(row["name"])
    for row in store.conn.execute("SELECT name FROM nations WHERE world_id=?", (wid,)).fetchall():
        names.add(row["name"])
    for row in store.conn.execute("SELECT name FROM objects WHERE world_id=?", (wid,)).fetchall():
        names.add(row["name"])
    for row in store.conn.execute(
            "SELECT name FROM nodes WHERE world_id=? AND name<>''", (wid,)).fetchall():
        names.add(row["name"])
    for row in store.conn.execute("SELECT title FROM story WHERE world_id=?", (wid,)).fetchall():
        names.add(str(row["title"] or ""))
    player = store.get_player(wid) or {}
    names.add(str(player.get("name") or "旅人"))
    return about in names


class EffectContext:
    """Everything an effect may touch, in one place."""

    def __init__(self, store, world_id: int, wm, rules, player, tick: int,
                 narrator=None, actions=None, logger=None):
        self.store = store
        self.world_id = world_id
        self.wm = wm
        self.rules = rules
        self.player = player
        self.tick = tick
        self.narrator = narrator
        self.actions = actions
        self.logger = logger

    # -- helpers
    def resolve_xy(self, eff: Dict[str, Any]) -> Optional[tuple]:
        if self.player is None:
            return None
        px, py = self.player.x, self.player.y
        try:
            if eff.get("x") is not None or eff.get("y") is not None:
                x = int(eff.get("x", px))
                y = int(eff.get("y", py))
            else:
                x = px + int(eff.get("dx", 0) or 0)
                y = py + int(eff.get("dy", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            return None
        if max(abs(x - px), abs(y - py)) > MAX_REACH:
            return None
        return x, y


def apply_program(ctx: EffectContext, program: Dict[str, Any]) -> List[str]:
    """Apply an action program; return human-readable log lines."""
    log: List[str] = []
    effects = program.get("effects") if isinstance(program, dict) else None
    if not isinstance(effects, list):
        return log
    for eff in effects[:MAX_EFFECTS]:
        if not isinstance(eff, dict):
            continue
        try:
            line = _apply_one(ctx, eff)
        except Exception as exc:  # noqa: BLE001 - one bad effect must not kill the turn
            line = None
            if ctx.logger:
                ctx.logger.warning("effect %s failed: %s", eff.get("op"), exc)
        if line:
            log.append(line)
    return log


def _apply_one(ctx: EffectContext, eff: Dict[str, Any]) -> Optional[str]:
    op = str(eff.get("op") or "").strip()
    store, wid = ctx.store, ctx.world_id

    if op == "none":
        return None

    if op == "set_tile":
        xy = ctx.resolve_xy(eff)
        if not xy:
            return None
        x, y = xy
        terrain = normalize(str(eff.get("terrain", "")))
        desc = str(eff.get("desc", ""))[:200]
        # a new terrain owns its detail text: never leave the previous tile's
        # "detail" (e.g. 旧草丛) behind for inspect to print.  Only an explicit
        # `detail` (or an explicit empty string) is written; otherwise it is
        # cleared — mirroring `desc` would just duplicate it.
        detail = str(eff.get("detail", ""))[:200]
        tile = store.get_tile(wid, x, y) or {}
        if is_solid(terrain):
            # Turning the player's own tile into a shaft/cave (digging down) is
            # allowed; making it solid on top of someone else is not.
            occupants = store.npcs_at(wid, x, y)
            if occupants:
                return f"（无法把（{x},{y}）变成{terrain}：{occupants[0]['name']}正站在这一格）"
        data = dict(tile.get("data") or {})
        if detail:
            data["detail"] = detail
        else:
            data.pop("detail", None)
        store.update_tile_fields(wid, x, y, terrain=terrain, desc=desc or None,
                                 data=data, updated_tick=ctx.tick)
        name = str(eff.get("name", ""))[:30]
        if name:
            store.update_tile_fields(wid, x, y, name=name)
        store.commit()
        return f"（{x},{y}）变为{terrain}" + (f"：{desc}" if desc else "")

    if op == "create_object":
        xy = ctx.resolve_xy(eff)
        if not xy:
            return None
        x, y = xy
        kind = normalize_kind(str(eff.get("kind", "object")))
        name = str(eff.get("name", ""))[:30] or "无名之物"
        # Never stack a second alive object with the same name on one tile:
        # replaying "dig" used to pile up duplicate shaft mouths.
        for existing in store.objects_at(wid, x, y):
            if existing.get("name") == name and existing.get("alive", 1):
                return f"「{name}」已经在这里了(#{existing['id']})"
        if kind in _OBJECT_SOLID:
            solid = int(_OBJECT_SOLID[kind])
        else:
            try:
                solid = 1 if int(eff.get("solid", 0) or 0) else 0
            except (TypeError, ValueError, OverflowError):
                solid = 0
        if solid:
            if ctx.player is not None and (ctx.player.x, ctx.player.y) == (x, y):
                return f"（无法把实心物体「{name}」放在你脚下）"
            occupants = store.npcs_at(wid, x, y)
            if occupants:
                return f"（无法把实心物体「{name}」放在{occupants[0]['name']}身上）"
            blockers = [o for o in store.objects_at(wid, x, y) if int(o.get("solid") or 0)]
            if blockers:
                return f"（这里已有实心物体「{blockers[0]['name']}」，无法再放「{name}」）"
        oid = store.add_object(wid, x, y, kind, name, str(eff.get("desc", ""))[:200],
                               solid=solid, tick=ctx.tick)
        store.commit()
        return f"出现「{name}」(#{oid})"

    if op == "destroy_object":
        try:
            oid = int(eff.get("id"))
        except (TypeError, ValueError, OverflowError):
            return None
        obj = store.get_object(oid)
        if not obj or not obj.get("alive", 1):
            return None
        if obj.get("world_id") != wid:
            return "（目标不在这个世界）"
        if ctx.player is not None:
            dist = max(abs(int(obj["x"]) - ctx.player.x), abs(int(obj["y"]) - ctx.player.y))
            if dist > MAX_REACH:
                return f"（{obj['name']}太远（{dist} 格），无法触及）"
        store.destroy_object(oid, tick=ctx.tick, desc=str(eff.get("desc", ""))[:200])
        store.commit()
        return f"「{obj['name']}」被摧毁"

    if op == "create_npc":
        xy = ctx.resolve_xy(eff)
        if not xy:
            return None
        x, y = xy
        name = str(eff.get("name", ""))[:20]
        if not name or store.find_npc_by_name(wid, name):
            return None
        tile = store.get_tile(wid, x, y)
        if tile is not None and is_solid(tile["terrain"]):
            return f"（{name}无法出现在不可通行的{tile['terrain']}上）"
        if ctx.player is not None and (ctx.player.x, ctx.player.y) == (x, y):
            return f"（{name}无法出现在你站着的格子上）"
        if store.npcs_at(wid, x, y):
            return f"（（{x},{y}）已经有人了，{name}无法出现）"
        if any(int(o.get("solid") or 0) for o in store.objects_at(wid, x, y)):
            return f"（（{x},{y}）被实心物体占据，{name}无法出现）"
        store.add_npc(wid, x, y, name, race=str(eff.get("race", "")),
                      role=str(eff.get("role", "")), personality=str(eff.get("personality", ""))[:60],
                      appearance=str(eff.get("appearance", ""))[:80], tick=ctx.tick)
        store.commit()
        return f"{name} 出现在（{x},{y}）"

    if op == "move_player":
        xy = ctx.resolve_xy(eff)
        if not xy:
            return None
        x, y = xy
        if ctx.player is not None and (x, y) == (ctx.player.x, ctx.player.y):
            return None
        from .entities import can_enter
        ok, reason = can_enter(store, wid, x, y, ctx.rules)
        if not ok:
            return f"（无法移动到（{x},{y}）：{reason}）"
        store.update_player(wid, x=x, y=y, updated_tick=ctx.tick)
        if ctx.player is not None:
            ctx.player.refresh()
        ctx.wm.mark_explored(x, y)
        store.commit()
        return f"你移动到（{x},{y}）"

    if op in ("damage_player", "heal_player", "damage_npc", "heal_npc"):
        return _vital(ctx, op, eff)

    if op == "set_npc":
        # pacify / enrage / change demeanour — the player-facing escape hatch
        # from a state that would otherwise gate all conversation
        name = str(eff.get("name") or eff.get("npc") or "").strip()
        npc = store.find_npc_by_name(wid, name) if name else None
        if not npc:
            return None
        from .sim import sim_state
        sim = sim_state(npc)
        for src, dst in (("anger", "anger"), ("morale", "morale"), ("hunger", "hunger"),
                         ("fatigue", "fatigue")):
            if isinstance(eff.get(src), (int, float)):
                sim[dst] = max(0.0, min(100.0, float(eff[src])))
        state = dict(npc.get("state") or {})
        state["sim"] = sim
        patch: Dict[str, Any] = {"state": state, "updated_tick": ctx.tick}
        if eff.get("hostile") is not None:
            patch["hostile"] = 1 if eff["hostile"] else 0
        if eff.get("mood") is not None:
            from .sim import normalize_mood
            canon = normalize_mood(eff.get("mood"))
            if canon:
                patch["mood"] = canon
        status = str(eff.get("status", "")).strip()
        if status:
            new_status = status[:24]
            old_status = str(npc.get("status") or "")
            if new_status != old_status:
                if old_status:
                    state["prev_status"] = old_status[:24]
                patch["status"] = new_status
        if isinstance(eff.get("hp"), (int, float)):
            patch["hp"] = max(0, min(int(npc["hp_max"]), int(eff["hp"])))
            if patch["hp"] == 0:
                patch["alive"] = 0
        if isinstance(eff.get("relation_value"), (int, float)):
            store.upsert_relation(wid, "npc", npc["name"], "player",
                                  str(eff.get("player", "旅人")),
                                  kind=str(eff.get("relation_kind", "中立"))[:16],
                                  value=int(eff["relation_value"]),
                                  note=str(eff.get("note", ""))[:160], tick=ctx.tick)
        store.update_npc(npc["id"], **patch)
        store.commit()
        return f"{npc['name']} 的状态改变了"

    if op == "grant":
        item = str(eff.get("item", "")).strip()[:30]
        if not item or ctx.player is None:
            return None
        try:
            qty = max(1, min(20, int(eff.get("qty", 1) or 1)))
        except (TypeError, ValueError, OverflowError):
            qty = 1
        state = ctx.player.data.get("state")
        state = dict(state) if isinstance(state, dict) else {}
        inv = normalize_inventory(state.get("inventory"))
        inv[item] = min(10 ** 9, inv.get(item, 0) + qty)
        state["inventory"] = inv
        store.update_player(wid, state=state)
        ctx.player.refresh()
        store.commit()
        return f"获得「{item}」x{qty}"

    if op == "set_weather":
        if ctx.player is None:
            return None
        chunk = ctx.wm.ensure_node(3, ctx.player.x, ctx.player.y)
        data = dict(chunk.get("data") or {})
        data["weather"] = str(eff.get("text", ""))[:20]
        store.update_node(chunk["id"], data=data, tick=ctx.tick)
        store.commit()
        return f"天气：{data['weather']}"

    if op == "event":
        text = str(eff.get("text", "")).strip()[:200]
        if not text:
            return None
        xy = ctx.resolve_xy(eff) or (0, 0)
        store.add_event(wid, ctx.tick, 3, None, xy[0], xy[1],
                        str(eff.get("kind", "action"))[:20], text)
        store.commit()
        return f"※ {text}"

    if op == "memory":
        name = str(eff.get("npc", "")).strip()
        npc = _npc_any(store, wid, name) if name else None
        text = str(eff.get("text", "")).strip()[:200]
        if not npc:
            msg = f"记忆被拒：人物「{name or '（空）'}」并不存在"
            _record_failure(ctx, msg)
            return f"（{msg}）"
        about = str(eff.get("about", "")).strip()[:32]
        if about and not _about_exists(store, wid, about):
            msg = f"记忆被拒：涉及的人或地「{about}」并不存在"
            _record_failure(ctx, msg)
            return f"（{msg}）"
        if not text:
            return None
        store.add_memory(wid, npc["id"], ctx.tick, str(eff.get("kind", "fact"))[:16], text,
                         about=about)
        store.prune_memories(npc["id"], keep=24)
        store.commit()
        return None

    if op == "relation":
        a_kind = str(eff.get("a_kind", "npc")).lower()
        b_kind = str(eff.get("b_kind", "npc")).lower()
        a_name, b_name = str(eff.get("a_name", ""))[:32], str(eff.get("b_name", ""))[:32]
        if a_kind not in ("nation", "npc") or b_kind not in ("nation", "npc"):
            msg = f"关系被拒：端点类型必须是 npc 或 nation（收到 {a_kind}/{b_kind}）"
            _record_failure(ctx, msg)
            return f"（{msg}）"
        if not _exists(ctx, a_kind, a_name) or not _exists(ctx, b_kind, b_name):
            missing = a_name if not _exists(ctx, a_kind, a_name) else b_name
            msg = f"关系 {a_name or '？'}→{b_name or '？'} 被拒：一方「{missing or '？'}」并不存在"
            _record_failure(ctx, msg)
            return f"（{msg}）"
        store.upsert_relation(wid, a_kind, a_name, b_kind, b_name,
                              kind=str(eff.get("kind", "中立"))[:16],
                              value=int(eff.get("value", 0) or 0),
                              note=str(eff.get("note", ""))[:160], tick=ctx.tick)
        store.commit()
        return f"关系变化：{a_name} -{eff.get('kind')}-> {b_name}"

    if op == "rule":
        ok, msg = ctx.rules.set_rule(str(eff.get("key", "")), eff.get("value"),
                                     reason=str(eff.get("reason", "")), tick=ctx.tick,
                                     source="player")
        return f"※ 世界规则改变：{msg}" if ok else (f"（规则被拒绝：{msg}）" if msg else None)

    if op == "hook":
        ok, msg = ctx.rules.add_hook(str(eff.get("hook", "")), str(eff.get("expr", "")),
                                     reason=str(eff.get("reason", "")), tick=ctx.tick,
                                     source="player")
        return f"※ 世界法则被改写：{msg}" if ok else f"（钩子被拒绝：{msg}）"

    if op == "remove_patch":
        target = str(eff.get("target", ""))
        return f"※ 世界法则复原：{target}" if ctx.rules.remove(target) else None

    if op == "learn" and ctx.actions is not None:
        ok, msg = ctx.actions.learn(eff, tick=ctx.tick, player=ctx.player)
        return f"※ 学会新动作「{msg}」" if ok else None

    if ctx.logger:
        ctx.logger.info("unknown effect op: %s", op)
    return None


def _vital(ctx: EffectContext, op: str, eff: Dict[str, Any]) -> Optional[str]:
    try:
        amount = int(eff.get("amount", 1) or 1)
    except (TypeError, ValueError, OverflowError):
        amount = 1
    amount = max(1, min(50, amount))
    store, wid = ctx.store, ctx.world_id
    if op == "damage_player" and ctx.player is not None:
        amount = max(1, int(round(amount * float(ctx.rules.get("damage_multiplier", 1.0)))))
        ctx.player.damage(amount)
        store.commit()
        return f"你受到 {amount} 点伤害（HP {ctx.player.hp}）"
    if op == "heal_player" and ctx.player is not None:
        amount = max(1, int(round(amount * float(ctx.rules.get("heal_multiplier", 1.0)))))
        ctx.player.heal(amount)
        store.commit()
        return f"你恢复了 {amount} 点生命（HP {ctx.player.hp}）"
    name = str(eff.get("npc", "")).strip() or str(eff.get("name", "")).strip()
    npc = store.find_npc_by_name(wid, name) if name else None
    if not npc or not npc.get("alive", 1):
        return None
    if op == "damage_npc":
        hp = max(0, int(npc["hp"]) - amount)
        store.update_npc(npc["id"], hp=hp, alive=1 if hp > 0 else 0, hostile=1, updated_tick=ctx.tick)
        store.commit()
        return f"{npc['name']} 受到 {amount} 点伤害" + ("，倒下了" if hp == 0 else "")
    hp = min(int(npc["hp_max"]), int(npc["hp"]) + amount)
    store.update_npc(npc["id"], hp=hp, updated_tick=ctx.tick)
    store.commit()
    return f"{npc['name']} 恢复了 {amount} 点生命"


def _exists(ctx: EffectContext, kind: str, name: str) -> bool:
    if not name:
        return False
    if kind == "nation":
        return ctx.store.get_nation(ctx.world_id, name) is not None
    return _npc_any(ctx.store, ctx.world_id, name) is not None


def terrain_passable(rules, terrain: str) -> bool:
    return rules.is_terrain_passable(terrain, not is_solid(terrain))
