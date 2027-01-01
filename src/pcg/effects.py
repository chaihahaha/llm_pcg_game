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

import re
from collections import deque
from typing import Any, Dict, List, Optional

from .entities import currency_name, normalize_inventory
from .genres import clean_world_text
from .terrain import is_solid, normalize, normalize_kind

MAX_REACH = 4          # Chebyshev distance from the player for world edits
MAX_EFFECTS = 12

_TIME_SKIP_RES = (
    re.compile(r"时间(?:跳跃|跳转|飞跃|快进|穿越)"),
    re.compile(r"(?:时光|岁月|光阴)(?:飞逝|倒流|穿越|跳跃).{0,12}?"
               r"(?:[百千万亿数十]+|[一二三四五六七八九十]+).{0,3}(?:年|载|世纪|甲子)"),
    re.compile(r"(?:过了|过去了|已过|历经|跨越|度过|等待了?|沉睡了?|睡了|一觉睡到"
               r"|一觉醒?来|转眼|眨眼|一晃|弹指).{0,10}?"
               r"(?:[百千万亿数十两]+|[一二三四五六七八九十]+).{0,4}"
               r"(?:年|载|世纪|甲子|天|日|夜|个?春秋|寒暑|轮?季节|个?四季)"),
    re.compile(r"(?:[百千万亿数十两]+|[一二三四五六七八九十]+)(?:多)?"
               r"(?:年|载|世纪|甲子)(?:之后|以后|后|过去|流逝)"),
    re.compile(r"(?:季节|四季|寒暑|岁月|日月|草木).{0,6}?(?:轮转|更替|轮回|变换|流转)"
               r".{0,8}?(?:[百千万亿数十]+|[一二三四五六七八九十]+)(?:次|回|遍)"),
)


def time_skip_claim(text: Any) -> str:
    """Return the phrase if text claims a time skip / multi-year passage.

    Free-form actions advance at most a few hours (``program_cost`` caps at
    24h).  A narrative or ``event`` saying "眨眼已过百年" / "时间跳跃，季节轮转
    百次" therefore fabricates a timeline that the tick counter never moved
    through.
    """
    raw = str(text or "")
    if not raw:
        return ""
    for pat in _TIME_SKIP_RES:
        m = pat.search(raw)
        if m:
            return m.group(0)
    return ""

_OBJECT_SOLID = {"rock": 1, "ruin": 1, "building": 1, "tree": 1, "ore": 1, "altar": 1}
_GENERIC_ABOUT = {"玩家", "旅人", "你", "自己", "我", "此地", "这里", "世界", "众人",
                  "所有人", "村子", "村庄", "城镇", "这片土地", "附近", "周围"}
_COORD_CHANGE_RE = re.compile(r"^（-?\d+,-?\d+）变为")


def is_failure_line(line: Any) -> bool:
    """Whether an apply_program log line reports a blocked/failed effect.

    Most failures are wrapped in fullwidth parentheses, but a successful
    ``set_tile`` line also begins with its coordinates in parentheses
    (``（x,y）变为grass``); don't confuse that with a rejection.
    """
    text = str(line or "")
    return text.startswith("（") and not _COORD_CHANGE_RE.match(text)


def _solid_flag(raw: Any) -> Optional[int]:
    """Parse an explicit tool-call ``solid`` flag; None means 'not provided'."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, (int, float)):
        return 1 if raw else 0
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("1", "true", "yes", "y", "是", "实心"):
            return 1
        if text in ("0", "false", "no", "n", "否", "可通行", ""):
            return 0
    return None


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


def _npc_reach_error(ctx: EffectContext, npc: Optional[dict]) -> Optional[str]:
    if ctx.player is None or not npc:
        return None
    dist = max(abs(int(npc["x"]) - ctx.player.x), abs(int(npc["y"]) - ctx.player.y))
    if dist > MAX_REACH:
        return f"（{npc['name']}太远（{dist} 格），无法触及）"
    return None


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


def _grant_qty(eff: Dict[str, Any]) -> int:
    raw_qty = eff.get("qty", 1)
    if raw_qty is None:
        raw_qty = 1
    try:
        qty = int(raw_qty)
    except (TypeError, ValueError, OverflowError):
        qty = 1
    if qty == 0:
        qty = 1
    return max(-20, min(20, qty))


def _disconnected_opened_warnings(ctx: EffectContext, opened: List[tuple]) -> List[str]:
    """Reality-check newly opened tiles: are they actually connected to the player?

    Models sometimes clear a single blocked tile across a thick mountain wall
    and narrate "a path is open", leaving an unreachable island of road.  The
    tile change itself is legitimate, but the turn output must not silently
    endorse an impossible passage, so append a factual note.
    """
    if not opened or ctx.store is None:
        return []
    store, wid = ctx.store, ctx.world_id
    if ctx.player is not None:
        px, py = int(ctx.player.x), int(ctx.player.y)
    else:
        row = store.get_player(wid) or {}
        px, py = int(row.get("x", 0)), int(row.get("y", 0))
    min_x = min([px] + [x for x, _ in opened]) - 8
    max_x = max([px] + [x for x, _ in opened]) + 8
    min_y = min([py] + [y for _, y in opened]) - 8
    max_y = max([py] + [y for _, y in opened]) + 8
    seen = {(px, py)}
    queue = deque([(px, py)])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if nx < min_x or nx > max_x or ny < min_y or ny > max_y:
                continue
            if (nx, ny) in seen:
                continue
            tile = store.get_tile(wid, nx, ny)
            if not tile or is_solid(str(tile.get("terrain") or "")):
                continue
            seen.add((nx, ny))
            queue.append((nx, ny))
    warnings: List[str] = []
    for x, y in opened:
        if (x, y) not in seen:
            warnings.append(f"（实况：新清出的（{x},{y}）仍被岩壁隔断，从你脚下走不到那里）")
    return warnings


def apply_program(ctx: EffectContext, program: Dict[str, Any]) -> List[str]:
    """Apply an action program; return human-readable log lines."""
    log: List[str] = []
    effects = program.get("effects") if isinstance(program, dict) else None
    if not isinstance(effects, list):
        return log
    effects = effects[:MAX_EFFECTS]
    # Remember which tiles were solid before the action, so after applying we
    # can reality-check whether newly opened tiles actually connect to the player.
    tile_before: Dict[tuple, str] = {}
    for eff in effects:
        if isinstance(eff, dict) and str(eff.get("op") or "").strip() == "set_tile":
            xy = ctx.resolve_xy(eff)
            if xy and xy not in tile_before:
                tile = ctx.store.get_tile(ctx.world_id, xy[0], xy[1]) or {}
                tile_before[xy] = str(tile.get("terrain") or "")
    # A trade/gift must be atomic: if the program promises an item AND takes
    # payment, an insufficient payment must not let the promised item be minted
    # first.  Preflight every negative grant before touching world state.
    needed: Dict[str, int] = {}
    needed_gold = 0
    for eff in effects:
        if isinstance(eff, dict) and str(eff.get("op") or "").strip() == "grant":
            qty = _grant_qty(eff)
            item = str(eff.get("item", "")).strip()[:30]
            if qty < 0 and item:
                if currency_name(item):
                    needed_gold += -qty
                else:
                    needed[item] = needed.get(item, 0) + (-qty)
    if (needed or needed_gold) and ctx.player is not None:
        state = ctx.player.data.get("state")
        inv = normalize_inventory(state.get("inventory") if isinstance(state, dict) else None)
        short = [f"「{it}」（需要 {n}，只有 {int(inv.get(it, 0))}）"
                 for it, n in needed.items() if int(inv.get(it, 0)) < n]
        gold_have = int(ctx.player.data.get("gold") or 0)
        if needed_gold > gold_have:
            short.append(f"金币（需要 {needed_gold}，只有 {gold_have}）")
        if short:
            msg = "身上的" + "、".join(short) + "不够，动作没有完成"
            if ctx.logger:
                ctx.logger.info("program aborted: %s", msg)
            return [f"（{msg}）"]
    for eff in effects:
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
    opened: List[tuple] = []
    for (x, y), prev_t in tile_before.items():
        if not prev_t or not is_solid(prev_t):
            continue
        now = str((ctx.store.get_tile(ctx.world_id, x, y) or {}).get("terrain") or "")
        if now and not is_solid(now):
            opened.append((x, y))
    if opened:
        log.extend(_disconnected_opened_warnings(ctx, opened))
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
        explicit_solid = _solid_flag(eff.get("solid")) if "solid" in eff else None
        if explicit_solid is not None:
            solid = explicit_solid
        elif kind in _OBJECT_SOLID:
            solid = int(_OBJECT_SOLID[kind])
        else:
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

    if op == "update_object":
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
        desc = clean_world_text(str(eff.get("desc", "") or "")).strip()[:200]
        new_solid = _solid_flag(eff.get("solid")) if eff.get("solid") is not None else None
        if not desc and new_solid is None:
            return None
        if new_solid == 1 and not int(obj.get("solid") or 0):
            if ctx.player is not None and (int(obj["x"]), int(obj["y"])) == (
                    ctx.player.x, ctx.player.y):
                return f"（无法把「{obj['name']}」变成挡路的物体：你正站在上面）"
            occupants = store.npcs_at(wid, int(obj["x"]), int(obj["y"]))
            if occupants:
                return f"（无法把「{obj['name']}」变成挡路的物体：{occupants[0]['name']}正站在上面）"
        old_desc = str(obj.get("desc") or "").strip()
        if desc and old_desc and "（原为：" not in desc and desc != old_desc:
            if "（原为：" in old_desc:
                base = old_desc.rsplit("（原为：", 1)[1].rstrip("）").strip()
            else:
                base = old_desc
            desc = f"{desc[:160]}（原为：{base[:100]}）"
        old_solid = int(obj.get("solid") or 0)
        kwargs: Dict[str, Any] = {"updated_tick": ctx.tick}
        if desc:
            kwargs["desc"] = desc
        if new_solid is not None:
            kwargs["solid"] = new_solid
        store.update_object(oid, **kwargs)
        store.commit()
        if not desc and new_solid is not None and new_solid != old_solid:
            return f"「{obj['name']}」现在{'可以通行了' if new_solid == 0 else '挡住了去路'}"
        return f"「{obj['name']}」现在的样子变了"

    if op == "move_object":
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
        xy = ctx.resolve_xy(eff)
        if not xy:
            return f"（目标格超出可达范围（距你超过 {MAX_REACH} 格），{obj['name']}没有移动）"
        x, y = xy
        if (x, y) == (int(obj["x"]), int(obj["y"])):
            return None
        tile = store.get_tile(wid, x, y)
        if tile is None:
            return f"（目标格（{x},{y}）不存在）"
        if is_solid(tile.get("terrain", "")):
            return f"（{obj['name']}无法移动到不可通行的{tile['terrain']}上）"
        if int(obj.get("solid") or 0):
            if ctx.player is not None and (ctx.player.x, ctx.player.y) == (x, y):
                return f"（实心物体「{obj['name']}」不能放到你脚下）"
            occupants = store.npcs_at(wid, x, y)
            if occupants:
                return f"（{occupants[0]['name']}正站在（{x},{y}））"
            blockers = [o for o in store.objects_at(wid, x, y)
                        if int(o.get("solid") or 0) and int(o["id"]) != oid]
            if blockers:
                return (f"（（{x},{y}）已有实心物体「{blockers[0]['name']}」，"
                        f"「{obj['name']}」无法移动到那里）")
        store.update_object(oid, x=x, y=y)
        store.commit()
        return f"「{obj['name']}」移动到（{x},{y}）"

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
        far = _npc_reach_error(ctx, npc)
        if far:
            return far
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
        note = clean_world_text(str(eff.get("note") or eff.get("reason") or "")).strip()
        if note:
            state["last"] = note[:80]
        status = str(eff.get("status", "")).strip()
        if not status and note:
            # Models often describe the new condition in ``note`` and omit
            # ``status``.  Keeping the old status ("饥饿难耐") after lowering
            # hunger contradicts the sim numbers we just wrote, so use the
            # note's first short clause as a concise status fallback.
            first = note
            for sep in ("，", "。", "；", ",", ";", "！", "!", "？", "?"):
                if sep in first:
                    first = first.split(sep, 1)[0]
            first = first.strip()
            if 2 <= len(first) <= 24:
                status = first
        if status:
            new_status = status[:24]
            old_status = str(npc.get("status") or "")
            if new_status != old_status:
                if old_status:
                    state["prev_status"] = old_status[:24]
                patch["status"] = new_status
            # Waking someone through set_npc must clear the canonical sim
            # condition as well, otherwise can_talk() still sees "sleeping"
            # and refuses conversation despite the visible "苏醒" status.
            if str(sim.get("condition") or "") in {
                    "sleeping", "unconscious", "fainted", "coma", "collapsed"}:
                blocked_words = ("昏睡", "昏倒", "昏迷", "沉睡", "未醒", "不醒",
                                 "死亡", "已逝", "被缚", "被俘")
                if not any(w in new_status for w in blocked_words):
                    sim["condition"] = ""
        if isinstance(eff.get("hp"), (int, float)):
            patch["hp"] = max(0, min(int(npc["hp_max"]), int(eff["hp"])))
            if patch["hp"] == 0:
                patch["alive"] = 0
        if isinstance(eff.get("relation_value"), (int, float)):
            store.upsert_relation(wid, "npc", npc["name"], "player",
                                  str(eff.get("player", "旅人")),
                                  kind=str(eff.get("relation_kind", "中立"))[:16],
                                  value=int(eff["relation_value"]),
                                  note=str(eff.get("note") or eff.get("reason") or "")[:160],
                                  tick=ctx.tick)
        store.update_npc(npc["id"], **patch)
        store.commit()
        return f"{npc['name']} 的状态改变了"

    if op == "grant":
        item = str(eff.get("item", "")).strip()[:30]
        if not item or ctx.player is None:
            return None
        qty = _grant_qty(eff)
        state = ctx.player.data.get("state")
        state = dict(state) if isinstance(state, dict) else {}
        inv = normalize_inventory(state.get("inventory"))
        recipient = str(eff.get("npc") or eff.get("name") or "").strip()
        pname = str(ctx.player.data.get("name") or "").strip()
        if currency_name(item):
            gold = int(ctx.player.data.get("gold") or 0)
            if qty < 0:
                take = min(gold, -qty)
                if take <= 0:
                    return "（身上没有金币，无法交出）"
                if recipient and recipient != pname:
                    target = _npc_any(store, wid, recipient)
                    if target:
                        store.add_memory(wid, target["id"], ctx.tick, "fact",
                                         f"对方送了我「金币」x{take}。",
                                         about=pname or "旅人")
                        store.prune_memories(target["id"], keep=24)
                store.update_player(wid, gold=gold - take)
                ctx.player.refresh()
                store.commit()
                return f"交出「金币」x{take}"
            if recipient and recipient != pname:
                target = _npc_any(store, wid, recipient)
                if not target:
                    return f"（找不到「{recipient}」，无法把「金币」x{qty}交给对方）"
                store.add_memory(wid, target["id"], ctx.tick, "fact",
                                 f"对方送了我「金币」x{qty}。", about=pname or "旅人")
                store.prune_memories(target["id"], keep=24)
                store.commit()
                return f"{target['name']} 收下了「金币」x{qty}"
            store.update_player(wid, gold=min(10 ** 9, gold + qty))
            ctx.player.refresh()
            store.commit()
            return f"获得「金币」x{qty}"
        if qty < 0:
            # Negative qty means handing over / consuming items (trades, gifts,
            # paying a toll).  It used to be clamped to +1, which minted goods
            # out of thin air whenever the model tried to pay with qty:-2.
            take = min(int(inv.get(item, 0)), -qty)
            if take <= 0:
                return f"（背包里没有「{item}」，无法交出）"
            left = int(inv.get(item, 0)) - take
            if left > 0:
                inv[item] = left
            else:
                inv.pop(item, None)
            state["inventory"] = inv
            if recipient and recipient != pname:
                target = _npc_any(store, wid, recipient)
                if target:
                    store.add_memory(wid, target["id"], ctx.tick, "fact",
                                     f"对方送了我「{item}」x{take}。",
                                     about=pname or "旅人")
                    store.prune_memories(target["id"], keep=24)
            store.update_player(wid, state=state)
            ctx.player.refresh()
            store.commit()
            return f"交出「{item}」x{take}"
        if recipient and recipient != pname:
            # Models often try to hand an item to an NPC with two grants: first
            # remove it from the player, then add it back with name=<npc>.  The
            # second call used to add the same item back into the PLAYER's bag,
            # so the player kept the gift AND the narrative said it was given.
            # NPCs have no inventory: the negative grant is the hand-over, and
            # a positive grant addressed to someone else is a receiver record.
            target = _npc_any(store, wid, recipient)
            if not target:
                return f"（找不到「{recipient}」，无法把「{item}」交给对方）"
            store.add_memory(
                wid, target["id"], ctx.tick, "fact",
                f"对方送了我「{item}」x{qty}。", about=pname or "旅人")
            store.commit()
            return f"{target['name']} 收下了「{item}」x{qty}"
        inv[item] = min(10 ** 9, int(inv.get(item, 0)) + qty)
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
        text = str(eff.get("text", "")).strip()[:200].replace("玩家", "你")
        if not text:
            return None
        skip = time_skip_claim(text)
        if skip:
            msg = (f"事件被拒：自由动作不能声明「{skip}」这类时间跳跃或长年流逝；"
                   "真实时间只会按本动作耗时推进")
            _record_failure(ctx, msg)
            return f"（{msg}）"
        xy = ctx.resolve_xy(eff) or (0, 0)
        node_id = None
        if ctx.wm is not None:
            try:
                chunk = ctx.wm.ensure_node(3, xy[0], xy[1])
                node_id = chunk.get("id") if chunk else None
            except Exception:  # noqa: BLE001 - event logging must not fail the action
                node_id = None
        store.add_event(wid, ctx.tick, 3, node_id, xy[0], xy[1],
                        str(eff.get("kind", "action"))[:20], text)
        store.commit()
        return f"※ {text}"

    if op == "complete_quest":
        if ctx.narrator is None:
            return "（当前无法结算任务）"
        note = str(eff.get("text") or eff.get("note") or "").strip()[:160]
        px = ctx.player.x if ctx.player is not None else 0
        py = ctx.player.y if ctx.player is not None else 0
        node_id = None
        if ctx.wm is not None:
            try:
                chunk = ctx.wm.ensure_node(3, px, py)
                node_id = chunk.get("id") if chunk else None
            except Exception:  # noqa: BLE001
                node_id = None
        title = ctx.narrator.complete_story(
            note=note, tick=ctx.tick, x=px, y=py, node_id=node_id)
        if not title:
            return "（当前没有进行中的任务）"
        store.commit()
        return f"※ 任务完成：「{title}」" + (f"（{note}）" if note else "")

    if op == "memory":
        name = str(eff.get("npc") or eff.get("name") or "").strip()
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
        # The player is not an npc row, but models naturally record "旅人→何婶"
        # relations.  Accept the player as an endpoint and canonicalise it to
        # the same (npc, player) shape dialogue writes, so edges merge instead
        # of being rejected or duplicated in reverse.
        pname = ""
        try:
            pname = str((getattr(ctx, "player", None) and ctx.player.data.get("name"))
                        or (store.get_player(wid) or {}).get("name") or "").strip()
        except Exception:  # noqa: BLE001 - best-effort player lookup
            pname = ""
        alias_names = {n for n in (pname, "旅人", "玩家", "你", "自己") if n}

        def _endpoint(kind: str, name: str) -> tuple:
            if kind == "player" or (kind in ("npc", "nation") and name in alias_names):
                return "player", (pname or name or "旅人")
            return kind, name

        a_kind, a_name = _endpoint(a_kind, a_name)
        b_kind, b_name = _endpoint(b_kind, b_name)
        if a_kind == "player" and b_kind != "player":
            a_kind, a_name, b_kind, b_name = b_kind, b_name, a_kind, a_name
        if a_kind not in ("nation", "npc") or b_kind not in ("nation", "npc", "player"):
            msg = f"关系被拒：端点类型必须是 npc、nation 或 player（收到 {a_kind}/{b_kind}）"
            _record_failure(ctx, msg)
            return f"（{msg}）"
        if not _exists(ctx, a_kind, a_name) or not _exists(ctx, b_kind, b_name):
            missing = a_name if not _exists(ctx, a_kind, a_name) else b_name
            msg = f"关系 {a_name or '？'}→{b_name or '？'} 被拒：一方「{missing or '？'}」并不存在"
            _record_failure(ctx, msg)
            return f"（{msg}）"
        existing = store.conn.execute(
            "SELECT kind, value, note FROM relations WHERE world_id=? AND ("
            "((a_kind=? AND a_name=? AND b_kind=? AND b_name=?) OR "
            "(a_kind=? AND a_name=? AND b_kind=? AND b_name=?))) LIMIT 1",
            (wid, a_kind, a_name, b_kind, b_name,
             b_kind, b_name, a_kind, a_name)).fetchone()
        raw_kind = str(eff.get("kind") or "").strip()
        rel_kind = (raw_kind or (existing["kind"] if existing else "") or "中立")[:16]
        raw_value = eff.get("value")
        if raw_value is None:
            rel_value = int(existing["value"]) if existing else 0
        else:
            try:
                rel_value = int(raw_value)
            except (TypeError, ValueError):
                rel_value = 0
        upserted = store.upsert_relation(
            wid, a_kind, a_name, b_kind, b_name, kind=rel_kind,
            value=rel_value, note=str(eff.get("note") or eff.get("reason") or "")[:160],
            tick=ctx.tick)
        if upserted is False:
            return None
        store.commit()
        return f"关系变化：{a_name} -{rel_kind}-> {b_name}"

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
    far = _npc_reach_error(ctx, npc)
    if far:
        return far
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
    if kind == "player":
        try:
            pname = str((getattr(ctx, "player", None) and ctx.player.data.get("name"))
                        or (ctx.store.get_player(ctx.world_id) or {}).get("name") or "").strip()
        except Exception:  # noqa: BLE001
            pname = ""
        return name == (pname or "旅人")
    if kind == "nation":
        return ctx.store.get_nation(ctx.world_id, name) is not None
    return _npc_any(ctx.store, ctx.world_id, name) is not None


def terrain_passable(rules, terrain: str) -> bool:
    return rules.is_terrain_passable(terrain, not is_solid(terrain))
