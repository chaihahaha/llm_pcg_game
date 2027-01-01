"""Terminal rendering: the 16x16 local view and per-tile inspection text.

No GUI — just text.  "Clicking a tile" is `inspect <x> <y>`.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

from .terrain import TERRAIN, default_desc, symbol_of

OBJ_SYM = {
    "rock": "o", "ruin": "+", "plant": "v", "tree": "T", "arcane": "%",
    "building": "b", "item": "i", "ore": "*", "water": "~", "track": ".",
    "altar": "&", "corpse": "x", "creature": "c", "object": "o", "feature": "o",
    "rot": "x", "food": "i", "crop": "v", "meat": "i", "ration": "i",
    "fire": "!", "lava": "!",
}

OBJ_LABEL = {
    "rock": "岩石", "ruin": "残骸", "plant": "植物", "tree": "树木", "arcane": "魔力物",
    "building": "建筑", "item": "物品", "ore": "矿脉", "water": "水源", "track": "痕迹",
    "altar": "祭坛", "corpse": "尸骸", "creature": "生物", "object": "物体", "feature": "地物",
    "rot": "腐坏物", "food": "食物", "crop": "作物", "meat": "肉食", "ration": "口粮",
    "fire": "火焰", "lava": "熔岩",
}

RUBBLE_SYM = "x"     # destroyed objects stay on the map as ruins
CORPSE_SYM = "†"     # so do the dead, otherwise killing leaves no trace


def default_label(terrain: str) -> str:
    return default_desc(terrain)


def object_symbol_legend() -> str:
    """Every object kind the renderer can draw, grouped by glyph."""
    groups: Dict[str, list] = {}
    for kind, sym in OBJ_SYM.items():
        label = OBJ_LABEL.get(kind, "物体")
        bucket = groups.setdefault(sym, [])
        if label not in bucket:
            bucket.append(label)
    body = " ".join(f"{sym}={'/'.join(labels)}" for sym, labels in groups.items())
    return "物体/角色符号：" + body + "\n  标记：@=你 汉字=人物 †=尸体 x=残迹"


def symbol_legend() -> str:
    """Full symbol table: every terrain, every object kind, and the markers."""
    terrain = " ".join(f"{sym}={label}" for _t, (sym, _s, label) in TERRAIN.items())
    return "地形：" + terrain + "\n" + object_symbol_legend()


def _npc_char(npc: dict) -> str:
    name = str(npc.get("name") or "?")
    return name[0] if name else "?"


def legend_line(wm, tiles: Dict, objs) -> str:
    """Explain exactly the symbols the player can currently see.

    The legend used to be a hardcoded subset, so `s` (sand), `m` (swamp),
    `!` (lava), `O` (cave) and friends appeared on screen with no explanation.
    It is now derived from the view itself, and enriched with whatever local
    names the model invented for those codes ("s=沙地（硫磺沙脊）").
    """
    glossary = {}
    try:
        glossary = wm.glossary()
    except Exception:  # noqa: BLE001 - a missing glossary must not break drawing
        glossary = {}

    present = {t["terrain"] for t in tiles.values() if isinstance(t, dict)} if tiles else set()
    # always explain the ones you will meet anywhere, then anything else on screen
    core = {"water", "grass", "forest", "hill", "mountain", "sand", "swamp"}
    entries = []
    for terrain, (symbol, _solid, label) in TERRAIN.items():
        if terrain not in present and terrain not in core:
            continue
        local = glossary.get(symbol) or glossary.get(terrain)
        name = label
        if local and local not in (label, terrain):
            name = f"{label}·{local}"
        entries.append(f"{symbol}={name}")

    # Object kinds share symbols with terrain on purpose (a ruin object looks
    # like ruins) — so fold them into the same entry instead of printing a
    # self-contradictory "+=遗迹" next to "+=ruin".
    by_symbol: Dict[str, str] = {}
    for entry in entries:
        sym = entry.split("=", 1)[0]
        by_symbol[sym] = entry.split("=", 1)[1]

    # objects are resolved per *instance*: a destroyed thing draws as rubble,
    # not as its old kind, so the legend must follow the same mapping as the map
    seen: Dict[str, str] = {}
    for o in (objs or []):
        alive = o.get("alive", 1)
        kind = o.get("kind", "object")
        sym = OBJ_SYM.get(kind, "o") if alive else RUBBLE_SYM
        label = OBJ_LABEL.get(kind, "物体") if alive else "残迹"
        seen.setdefault(sym, label)

    extra = []
    for sym, label in seen.items():
        if sym in by_symbol:
            if label not in by_symbol[sym]:
                by_symbol[sym] = f"{by_symbol[sym]}/{label}"
        elif label not in extra:
            extra.append(f"{sym}={label}")

    tail = "@=你 汉字=人物 †=尸体"
    first = "符号：" + " ".join(f"{s}={v}" for s, v in by_symbol.items())
    second = "      " + " ".join(extra + [tail])
    return first + "\n" + second


def render_view(wm, cx: int, cy: int, size: int = 16, player=None) -> str:
    store = wm.store
    world_id = wm.world_id
    x0, y0 = cx - size // 2, cy - size // 2
    tiles = wm.view_tiles(cx, cy, size)

    grid: Dict[Tuple[int, int], str] = {}
    for (tx, ty), tile in tiles.items():
        grid[(tx, ty)] = symbol_of(tile["terrain"])

    objs = store.objects_near(world_id, cx, cy, size // 2 + 1, limit=200, alive_only=False)
    for o in objs:
        # ruins stay visible: destruction is a change of state, not erasure
        grid[(o["x"], o["y"])] = (OBJ_SYM.get(o.get("kind", "object"), "o")
                                  if o.get("alive", 1) else RUBBLE_SYM)

    npcs = store.npcs_near(world_id, cx, cy, size // 2 + 1, limit=100, alive_only=False)
    for n in npcs:
        grid[(n["x"], n["y"])] = _npc_char(n) if n.get("alive", 1) else CORPSE_SYM

    # Safety net: NPCs are not supposed to share the player's cell (the engine
    # refuses such moves), but a save written before that rule can still hold
    # one — and then '@' would silently hide them, so we say so explicitly.
    sharing = []
    if player is not None:
        sharing = [n for n in npcs if n["x"] == player.x and n["y"] == player.y]
        grid[(player.x, player.y)] = "@"

    header1 = "    " + "".join(str((x0 + i) // 10 % 10) for i in range(size))
    header2 = "    " + "".join(str((x0 + i) % 10) for i in range(size))
    lines = [header1, header2]
    for j in range(size):
        row = "".join(grid.get((x0 + i, y0 + j), "?") for i in range(size))
        marker = ""
        if player is not None and y0 + j == player.y:
            marker = " <-你"
            if sharing:
                marker += "（同格：" + "、".join(n["name"] for n in sharing) + "）"
        lines.append(f"{y0 + j:4d}{row}{marker}")

    lines.append("")
    lines.append(legend_line(wm, tiles, objs))
    if npcs:
        from .sim import mood_label
        living = [n for n in npcs if n.get("alive", 1)]
        near = sorted(living, key=lambda n: abs(n["x"] - cx) + abs(n["y"] - cy))[:6]
        if near:
            lines.append("附近人物：" + "，".join(
                f"{n['name']}({n['role']},{mood_label(n.get('mood')) or '平静'})[{n['x']},{n['y']}]"
                for n in near))
    return "\n".join(lines)


def render_tile_info(wm, x: int, y: int, describe: bool = True) -> str:
    store = wm.store
    world_id = wm.world_id
    tile = wm.ensure_tile_desc(x, y) if describe else wm.tile_at(x, y)
    chunk = wm.ensure_node(3, x, y)
    zone = wm.ensure_node(2, x, y)
    region = wm.ensure_node(1, x, y)

    local = {}
    try:
        local = wm.glossary()
    except Exception:  # noqa: BLE001
        local = {}
    local_name = local.get(symbol_of(tile["terrain"])) or local.get(tile["terrain"])
    terrain_label = f"地形：{tile.get('name') or default_label(tile['terrain'])}" \
                    f"（{tile['terrain']}"
    if local_name and local_name not in (tile.get("name") or ""):
        terrain_label += f"，本地称「{local_name}」"
    terrain_label += "）"
    lines = [
        f"=== 格子 ({x}, {y}) ===",
        terrain_label,
        f"归属：{region.get('name','')} › {zone.get('name','')} › {chunk.get('name','')}",
        f"描述：{tile.get('desc') or '（尚未细看）'}",
    ]
    detail = (tile.get("data") or {}).get("detail")
    if detail:
        lines.append(f"细节：{detail}")

    objects = store.objects_at(world_id, x, y)
    if objects:
        lines.append("物体：")
        for o in objects:
            hp = f"，耐久 {o['hp']}/{o['hp_max']}" if o.get("hp_max") else ""
            lines.append(f"  · {o['name']}（{o['kind']}{hp}）：{o['desc'] or '没有更多说明。'}")
    debris = [o for o in store.objects_at(world_id, x, y, alive_only=False) if not o.get("alive", 1)]
    if debris:
        lines.append("残迹：")
        for o in debris:
            when = (o.get("state") or {}).get("destroyed_tick")
            lines.append(f"  · {o['name']}（已毁于第{int(when)//24+1}天）：{o['desc']}")

    npcs = store.npcs_at(world_id, x, y)
    if npcs:
        from .sim import mood_label
        lines.append("人物：")
        for n in npcs:
            lines.append(f"  · {n['name']}（{n['race']} {n['role']}，"
                         f"{mood_label(n.get('mood')) or '平静'}，"
                         f"HP {n['hp']}/{n['hp_max']}）：{n['personality'] or '看不出情绪。'}")
    bodies = [n for n in store.npcs_at(world_id, x, y, alive_only=False) if not n.get("alive", 1)]
    if bodies:
        lines.append("尸体：")
        for n in bodies:
            lines.append(f"  · {n['name']}（{n['race']} {n['role']}，已死）："
                         f"{(n.get('state') or {}).get('last') or '静静地躺着。'}")

    events = store.events_for_player(world_id, x, y, 1, limit=3)
    if events:
        texts = [(e.get("summary") or "").strip()[:50] for e in events]
        texts = [t for t in texts if t]
        if texts:
            lines.append("此处发生过：" + "；".join(texts))
    return "\n".join(lines)


def format_event(ev: dict) -> str:
    """A history line: the model's prose if it exists, otherwise a Chinese fact.

    Engine events deliberately carry no authored text.  When narration has not
    caught up yet, render the structured fact through the same pure-Chinese
    formatter the narrator reads: raw English keys and internal ids such as
    ``actor_id`` must never leak to the player.
    """
    text = (ev.get("summary") or "").strip()
    if text:
        return text
    data = ev.get("data") or {}
    if not data:
        return f"[{ev.get('kind', '事件')}]"
    if data.get("action") == "generated":
        lod = {0: "世界", 1: "区域", 2: "子区域", 3: "地块"}.get(
            int(data.get("lod", 3) or 3), "地域")
        return f"{lod}「{data.get('name', '')}」生成"
    from . import prompts
    line = prompts.fact_to_chinese(ev)
    return re.sub(r"^第\d+天\d{2}时\s*", "", line).strip() or "发生了一件事"


def render_status(player, tick: int, weather: str = "", quest: Optional[dict] = None,
                  llm_stats: Optional[dict] = None) -> str:
    day, hour = int(tick) // 24 + 1, int(tick) % 24
    bits = [f"[第{day}天 {hour:02d}:00]",
            f"HP {player.hp}/{player.data['hp_max']}",
            f"Lv{player.data['level']}",
            f"ATK {player.data['atk']}",
            f"金币 {player.data['gold']}",
            f"位置 ({player.x},{player.y})"]
    if weather:
        bits.append(f"天气 {weather}")
    if quest:
        bits.append(f"任务「{quest['title']}」")
    if llm_stats:
        bits.append(f"LLM 实调{llm_stats.get('calls',0)}/缓存{llm_stats.get('cache_hits',0)}")
    return " | ".join(bits)


def render_help() -> str:
    return (
        "指令：\n"
        "  look / l                 刷新周围 16x16 视图\n"
        "  move <w|a|s|d|n|s|e|nw|...>   向一个方向移动一格\n"
        "  goto <x> <y>             覆写到指定坐标（一次一格，可重复）\n"
        "  inspect [x y]            查看格子说明（“点击”格子，缺省为脚下）\n"
        "  talk [名字] [说的话]      与相邻人物对话（LLM 实时生成）\n"
        "  attack [名字]            攻击相邻目标（Python 战斗逻辑）\n"
        "  wait [小时]              原地等待，推进世界演化\n"
        "  do <自由描述>            让大模型把你想要的任何事变成行动（挖地/砍树/施法…）\n"
        "                          例：do 向下挖一条通往地底的竖井    未识别的输入默认走这里\n"
        "  actions                  查看已学会的动作（可重复 do <名字>）\n"
        "  rules                    查看被改写过的世界法则与钩子（monkey patch）\n"
        "  legend                   查看完整符号表与本世界的地名用词\n"
        "  story                    查看当前任务\n"
        "  complete [说明]          完成当前任务（也可用 do 让模型在真正达成目标时自动结算）\n"
        "  newstory                 让说书人立刻生成新任务\n"
        "  journal [n]              查看最近事件\n"
        "  world                    查看世界圣经（国家/魔法/科技）\n"
        "  stats                    查看数据库与 LLM 统计\n"
        "  auto <n>                 自动探索 n 步\n"
        "  help / quit"
    )
