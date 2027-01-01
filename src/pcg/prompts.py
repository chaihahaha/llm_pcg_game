"""Prompt construction.

Rule 1: the system prompt is byte-identical for every call -> llama.cpp prompt
cache is reused across the whole session.
Rule 2: every prompt carries a machine hint ``[[TASK:x]]`` and ``[[SEED:n]]``
so the MockBackend can stand in for the real model.
Rule 3: prompts never contain raw world state, only bounded digests.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .effects import MAX_REACH
from .terrain import TERRAIN, legend_text

SYSTEM = (
    "你是一个开放世界沙盒生成与推演引擎，服务于一个文字 roguelike 游戏。"
    "世界的历史演化、国家、民族、魔法、科技、矿产、农业、天气、地点描述与人物对话都由你决定。\n"
    "硬性要求：\n"
    "1) 若本次任务提供了工具，就用工具调用表达结构化操作，把给玩家看的叙事放在普通回复文本里；"
    "未提供工具或工具不可用时，只输出一个 JSON 对象，不要 markdown 代码块、不要解释、不要多余文字。\n"
    "2) 所有自然语言文本使用简体中文；描述要具体、感官化、有细节，避免空洞套话。\n"
    "3) 保持与前文设定的世界观、地理、人物、历史一致；不要引入与既有设定矛盾的元素。\n"
    "4) 名字与文风：国名/地名/族名用常见汉字组合，符合题材语感，避免直接使用现实国家或真实人名；"
    "不要堆砌生造词根或伪科学术语；所有非日常专名都必须有通俗解释并来自世界专名表，描述写玩家能懂的动作、物件与利害。\n"
    "5) 数值和枚举必须遵守工具参数或字段说明，不要越界。\n"
    "6) 若某项信息未知，给出合理且克制的推断，不要写“未知”“无法确定”。\n"
)

def build(world_bible: str, task_text: str) -> List[dict]:
    """Assemble the message list.  Prefix order is stable for prompt caching."""
    messages: List[dict] = [{"role": "system", "content": SYSTEM}]
    if world_bible:
        messages.append({"role": "system", "content": world_bible})
    messages.append({"role": "user", "content": task_text})
    return messages


def world_field(world: Dict[str, Any], key: str, default: str = "") -> str:
    """Read a world-bible field consistently.

    ``Store.get_world`` keeps generated fields (magic_system, tech_baseline,
    cosmology, ...) inside ``world["data"]``; older callers/tests sometimes
    pass a flat dict.  The bible used to read only the top level, so those two
    lines were always empty in every prompt.
    """
    data = world.get("data") if isinstance(world, dict) else None
    if isinstance(data, dict):
        val = data.get(key)
        if val not in (None, ""):
            return str(val)
    if isinstance(world, dict):
        val = world.get(key)
        if val not in (None, ""):
            return str(val)
    return default


def world_bible(world: Dict[str, Any], nations: Sequence[Dict[str, Any]], extra: str = "") -> str:
    """Compact, stable digest of the top LOD (genre + glossary + constraints)."""
    from .genres import (get_genre, looks_like_terrain_labels, normalize_glossary,
                         normalize_touchstones)

    data = world.get("data") if isinstance(world, dict) and isinstance(world.get("data"), dict) else {}
    lines = ["[世界圣经]"]
    genre_key = world_field(world, "genre", "").strip()
    preset = get_genre(genre_key) if genre_key else None
    if preset:
        lines.append(
            f"题材：{preset['label']}｜技术上限：{preset['tech_cap'][:60]}"
            f"｜魔法上限：{preset['magic_cap'][:60]}")
    lines.append(f"世界名：{world.get('name','')}｜纪元：{world.get('era','')}")
    premise = world_field(world, "premise", "").strip()
    if premise:
        lines.append(f"前提：{premise[:50]}")
    lines.append(f"魔法体系：{world_field(world, 'magic_system')[:80]}")
    lines.append(f"科技基线：{world_field(world, 'tech_baseline')[:80]}")
    lines.append(f"世界概要：{str(world.get('summary',''))[:160]}")
    tension = world_field(world, "tension", "").strip()
    if tension:
        lines.append(f"核心矛盾：{tension[:60]}")
    hook = world_field(world, "player_hook", "").strip()
    if hook:
        lines.append(f"玩家来历：{hook[:60]}")
    touch = normalize_touchstones(data.get("touchstones")) if data else []
    if not touch and isinstance(world, dict):
        touch = normalize_touchstones(world.get("touchstones"))
    if touch:
        lines.append("文化锚点：" + "、".join(touch[:3]))
    raw_gl = data.get("glossary") if data else world.get("glossary") if isinstance(world, dict) else None
    if looks_like_terrain_labels(raw_gl):
        raw_gl = None
    glossary = normalize_glossary(raw_gl)
    if glossary:
        lines.append("专名表（只能用这些专名与常见日常汉语）：" + "；".join(
            f"{k}={v}" for k, v in list(glossary.items())[:6]))
    if nations:
        ns = "；".join(
            f"{n.get('name','')}({n.get('race','')},{n.get('gov','')},科技{n.get('tech','')},"
            f"魔法{n.get('magic','')})" for n in nations[:6]
        )
        lines.append(f"主要国家：{ns}")
    if extra:
        lines.append(extra)
    lines.append(
        "用词约束：专有名词只能使用专名表、既有名录与常见日常汉语；"
        "禁止新造未入表的术语，禁止堆砌生造词根；不得超出题材的技术/魔法上限。"
        if preset else
        "用词约束：专有名词只能使用既有专名与常见日常汉语；禁止新造未入表的术语或堆砌生造词根。")
    return "\n".join(lines)


# ---------------------------------------------------------------- generation

def world_task(seed: int, hint: str = "", genre: str = "frontier",
               feedback: Any = "") -> str:
    from .genres import resolve_genre

    key, preset = resolve_genre(genre, seed)
    fb = ""
    if feedback:
        reasons = (list(feedback) if isinstance(feedback, (list, tuple))
                   else [str(feedback)])
        fb = ("\n【上一次输出的问题】\n- " + "\n- ".join(str(r) for r in reasons)
              + "\n请逐条修正这些问题，然后重新输出完整 JSON；不要省略字段。\n")
    return (
        f"[[TASK:world]][[GENRE:{key}]][[SEED:{seed}]]\n"
        "请按以下题材设定创造一个玩家容易理解、有戏剧张力的世界（不是术语谜语）：\n"
        f"题材：{preset['label']}——{preset['summary']}\n"
        f"技术上限：{preset['tech_cap']}\n"
        f"魔法上限：{preset['magic_cap']}\n"
        f"熟悉锚点参考：{'、'.join(preset['anchors'])}\n"
        f"叙事基调：{preset['tone']}\n"
        f"禁用词根（不得出现在世界名、国名、族名、专名表、前提与锚点里）："
        f"{'、'.join(preset['forbidden_roots'])}\n"
        "命名与文风规则：\n"
        "1) 国名/地名/族名用常见汉字自然组合，像玩家耳熟能详的叫法；同一字根不得复用在两个以上国名。\n"
        "2) 不要堆砌生造词；所有非日常专名都必须列入 glossary，每个解释严格 ≤12 字"
        "（建议 6-10 字，如“乡里供奉的无名石龛”）；超过 12 字会被判不合格。\n"
        "3) 描述写玩家能懂的具体动作、物件、利害与生活细节"
        "（如“北境三郡连年歉收，盐价翻了三倍”），不要写“裂辉指数式衰减”这类看不懂的伪术语。\n"
        "4) 除字段名与枚举值外，所有文本（世界名、纪元、国名、概要、关系备注等）"
        "只能使用简体中文，不得夹带任何英文单词。\n"
        + (f"额外要求：{hint}\n" if hint else "")
        + fb
        + "\n输出 JSON（只输出一个对象）："
        '{"name":"世界名(2-5字，常见汉字)","era":"当前纪元名(2-6字)",'
        '"premise":"一句话通俗前提(≤40字，白话，不许生造词)",'
        '"glossary":{"专名1":"≤12字解释","专名2":"≤12字解释"},'
        '"touchstones":["熟悉文化锚点1","文化锚点2","文化锚点3"],'
        '"tension":"当前核心矛盾(1句，≤40字)","player_hook":"玩家为何在此(1句，≤40字)",'
        '"cosmology":"世界起源/民间信仰(30-60字)",'
        '"magic_system":"魔法体系与代价(40-80字，不得超出题材上限)",'
        '"tech_baseline":"主流科技水平(20-40字，不得超出题材上限)",'
        '"summary":"世界现状(60-120字，写清普通人的处境)",'
        '"nations":[{"name":"国名(2-5字，常见汉字)","race":"主体民族",'
        '"gov":"政体","tech":"科技标签(2-4字)","magic":"魔法亲和(2-6字)",'
        '"resources":["矿产或农产品"],"summary":"国家概要(20-40字)","capital_x":整数,"capital_y":整数}],'
        '"relations":[{"a":"国名A","b":"国名B","kind":"敌对|盟友|贸易|冷战|朝贡|世仇",'
        '"value":-5到5的整数,"note":"关系由来(15-30字)"}]}\n'
        "glossary 给 1-5 个非日常专名，第一项必须是最核心的超自然（或最独特）概念；"
        "其余只给玩家必须知道的地名、组织或独特事物。\n"
        "touchstones 给 3 个熟悉的文化锚点（如 秋收/驿道/盐税/商帮/庙会/矿工工会）。\n"
        "nations 数量 3-5 个，capital 坐标范围 0-600；同一字根不得复用在两个以上国名。\n"
        "relations 给出 3-6 条国家之间的关系边，a/b 必须是上面 nations 里的国名。"
    )


def region_task(seed: int, world_name: str, rx: int, ry: int, size: int, hint: str = "") -> str:
    return (
        f"[[TASK:region]][[SEED:{seed}]]\n"
        f"在世界「{world_name}」中生成一块区域（左上角坐标 {rx},{ry}，边长 {size} 格）。"
        + (f"\n已知：{hint}" if hint else "")
        + "\n输出 JSON："
        '{"name":"区域名","climate":"气候(6-12字)","biome_mix":[["地形名",权重],...],'
        '"cultures":["当地文化特征"],"nations_present":["在此有势力的国家名或自治势力"],'
        '"features":[{"name":"显著地点","kind":"地貌类型","desc":"描述(20-40字)"}],'
        '"hazards":["危险"],"summary":"区域概要(50-100字)"}\n'
        f"biome_mix 权重之和为 1，地形名只能取：{legend_text()}。features 2-4 个。"
        "所有文本字段只能使用简体中文，不得夹带英文单词。"
    )


def zone_task(seed: int, region: Dict[str, Any], zx: int, zy: int, size: int) -> str:
    feats = "；".join(f"{f.get('name','')}({f.get('desc','')})"
                      for f in (region.get("data", {}).get("features") or [])[:3])
    return (
        f"[[TASK:zone]][[SEED:{seed}]]\n"
        f"父级区域「{region.get('name','')}」，气候 {region.get('data',{}).get('climate','')}，"
        f"概要：{str(region.get('summary',''))[:120]}\n"
        f"区域内已知显著地点：{feats or '无'}\n"
        f"请细化其中一块子区域（左上角 {zx},{zy}，边长 {size} 格）。输出 JSON："
        '{"name":"地点名","biome_mix":[["地形名",权重],...],'
        '"features":[{"name":"地物名","kind":"ruins|water|rock|arcane|building","desc":"描述(20-40字)"}],'
        '"hazards":["危险"],"npc_seeds":[{"name":"人名","race":"民族","role":"身份","personality":"性格(10-20字)"}],'
        '"summary":"子区域概要(40-80字)"}\n'
        f"地形名只能取：{legend_text()}。features 2-4 个，npc_seeds 1-3 个。"
        "所有文本字段只能使用简体中文，不得夹带英文单词。"
    )


def chunk_task(seed: int, zone: Dict[str, Any], cx: int, cy: int, size: int,
               existing_npcs: Optional[list] = None,
               existing_places: Optional[list] = None) -> str:
    feats = "；".join(f"{f.get('name','')}" for f in (zone.get("data", {}).get("features") or [])[:3])
    maxc = size - 1
    roster = ""
    if existing_places:
        names = [str(x).strip() for x in existing_places if str(x).strip()][:12]
        if names:
            roster += (
                "【同区域已有地块名（新地块不得重名或只改一字）】"
                + "、".join(dict.fromkeys(names)) + "\n"
            )
    if existing_npcs:
        briefs = []
        for n in existing_npcs[:24]:
            if not isinstance(n, dict):
                continue
            label = "".join(str(x or "") for x in (n.get("race"), n.get("role"))) or "居民"
            briefs.append(f"{n.get('name', '')}（{label}）")
        if briefs:
            roster += (
                "【附近已有居民（已经真实存在于世界中，不要重复生成他们）】"
                + "；".join(briefs) + "\n"
                "★ npcs 里的 name 必须是这些名字之外的新人物，不得同名、不得改字复用，"
                "也不得为已有角色生成分身；若本块有他们的亲友，可在 relations 里用上面的原名引用。\n"
            )
    return (
        f"[[TASK:chunk]][[BIOME:{_dominant(zone)}]][[SEED:{seed}]][[POS:{cx},{cy}]]\n"
        f"父级子区域「{zone.get('name','')}」概要：{str(zone.get('summary',''))[:120]}\n"
        f"附近地名：{feats or '无'}\n"
        f"{roster}"
        f"生成其中一块 {size}x{size} 的地块（左上角世界坐标 {cx},{cy}）。"
        f"用 {size}x{size} 的网格（x 向右 0-{maxc}，y 向下 0-{maxc}）描述地貌。输出 JSON："
        '{"name":"地块地名(2-6字，像真实地名)","summary":"地块概要(30-60字)","weather":"当前天气(4-10字)",'
        '"patches":[{"terrain":"地形名","x":0,"y":0,"w":8,"h":16},'
        '{"terrain":"地形名","x":8,"y":0,"w":8,"h":9}],'
        '"features":[{"x":0,"y":0,"kind":"rock|ruin|plant|arcane|water|building","name":"名称","desc":"描述(15-35字)"}],'
        '"npcs":[{"x":0,"y":0,"name":"人名","race":"民族","role":"身份","personality":"性格",'
        '"appearance":"稳定可复用的外貌特征(15-30字)",'
        '"traits":["残障或体质特征，如 盲/聋/哑/跛/独眼/老人/孩童，可为空"]}],'
        '"relations":[{"a":"人名","b":"另一个人名或国名","kind":"盟友|敌对|亲属|债主|师徒|雇主|同乡",'
        '"value":-5到5,"note":"关系由来(10-25字)"}],'
        '"terrain_names":{"用到的地形字符":"本地叫法(2-6字)"}}\n'
        "请给这块地起一个 2-6 字的中文地名（name 字段），不要用“地块 x,y”这类编号。\n"
        f"patches 为 3-6 个矩形地块，x/y 是左上角坐标(0-{maxc})，w/h 至少 2，"
        "矩形可重叠（后面的覆盖前面的），未覆盖处会按主导地形自动填充。"
        f"地形名只能取：{legend_text()}\n"
        "地形要与父区域一致（以主导地形为主，水/林/丘陵点缀），避免全图单一地形。"
        f"features 2-4 个，npcs 0-2 个，坐标必须是 0-{maxc} 的整数。"
        "relations 可为空数组；若有 npcs 且彼此相识（同乡、雇主、仇家等），给 1-3 条。"
        "★ terrain_names 是给玩家看的**本地叫法**：为你实际用到的每个地形字符给一个当地名称"
        "（2-6 字，带地域/世界观色彩，如 {\"s\":\"硫磺沙脊\",\"m\":\"酸泥沼\",\"%\":\"魔力渗漏带\"}），"
        "这样图例和查看时就能解释这些符号，玩家不会看到一堆没有说明的字母。"
        "★ npcs 的 x/y 必须落在【可通行】的地形上（草甸/高草/沙地/农田/道路/遗迹等），"
        "不要把人放在森林(T)、山岩(#)、水(~)、熔岩(!)里，否则玩家永远走不到他身边。"
        "★ 地物与概要只写当前静态可见的景物与痕迹，不得暗示存在未列入 npcs 的活人正在求救、"
        "被困或持续制造声响（如「深处传来呼救声」「拍土声还没停」「屋里有人呻吟」）；"
        "除非对应人物确实在 npcs 中，否则不要写这类悬而未决的活人线索。\n"
        "所有文本字段（地名、概要、地物、人物、关系备注、地形本地叫法）"
        "只能使用简体中文，不得夹带英文单词。"
    )


def tile_task(seed: int, tile: Dict[str, Any], zone_name: str, chunk_summary: str,
              neighbors: str, objects: str) -> str:
    return (
        f"[[TASK:tile]][[TERRAIN:{tile.get('terrain','grass')}]][[SEED:{seed}]]\n"
        f"所在子区域：{zone_name}｜地块概要：{str(chunk_summary)[:100]}\n"
        f"相邻地形：{neighbors or '未知'}\n"
        f"格上物体：{objects or '无'}\n"
        f"请为这一格（世界坐标 {tile.get('x')},{tile.get('y')}）写具体描述。输出 JSON："
        '{"name":"地形短名(2-6字)","desc":"感官化描述(30-60字)","detail":"再细看会注意到的细节(20-50字)"}'
        "\n描写只写静止的景物、气味、痕迹与天气；格上物体与人物以【格上物体】为准，"
        "不得凭空添加正在求救的被困者、持续传来的呼救声或拍土声之类的活人线索。"
        "\n所有文本字段只能使用简体中文，不得夹带英文单词。"
    )


# ---------------------------------------------------------------- evolution

EVOLVE_CHANGES_DOC = (
    "changes 每条按 type 填字段："
    "object 用 {\"type\":\"object\",\"id\":既有物体编号(整数),\"desc\":\"更新后的完整现状，"
    "保留旧貌线索\"}，彻底毁坏可用 {\"type\":\"object\",\"id\":整数,\"destroyed\":true}；"
    "npc 用 {\"type\":\"npc\",\"name\":\"既有NPC名\",\"mood\":\"情绪\",\"status\":\"当前处境\","
    "\"note\":\"发生了什么\",\"hp_delta\":整数,\"move\":[dx,dy]}；"
    "relation 用 {\"type\":\"relation\",\"a_kind\":\"npc或nation\",\"a_name\":\"..\","
    "\"b_kind\":\"npc或nation\",\"b_name\":\"..\",\"kind\":\"盟友|敌对|贸易|债主|亲属|师徒|世仇\","
    "\"value\":-5到5的整数,\"note\":\"原因\"}；"
    "tile 用 {\"type\":\"tile\",\"x\":世界坐标整数,\"y\":世界坐标整数,"
    "\"terrain\":\"地形名\",\"desc\":\"变化描述\"}；"
    "memory 用 {\"type\":\"memory\",\"name\":\"既有NPC名\",\"kind\":\"fact|promise|grudge|debt|goal\","
    "\"text\":\"会记住的事\"}；"
    "new_object 用 {\"type\":\"new_object\",\"x\":世界坐标,\"y\":世界坐标,\"kind\":\"物体类型\","
    "\"name\":\"名称\",\"desc\":\"描述\"}；"
    "new_npc 用 {\"type\":\"new_npc\",\"x\":世界坐标,\"y\":世界坐标,\"name\":\"人名\","
    "\"race\":\"民族\",\"role\":\"身份\",\"personality\":\"性格\"}。"
    "object 的最新现状必须写在 desc（不能只写 note）；relation 的 value 必须是整数，"
    "不能填整句说明，且 kind 与 note 必须填写。"
    "relation 与 memory 不要填 set 字段：relation 写 kind/value/note，memory 写 text。"
    "同一个既有 NPC 必须逐字使用原名，不得写别名或改字（如把「常六」写成「枯六」）；"
    "不要新造与既有 NPC 名字相近的人物。"
    "若 status 或 note 写某人已离开、启程、动身、北上、南下或迁走，必须同时填写该 NPC 的 move，"
    "否则系统会拒绝这条变更；没有实际移动时不要写他已经离开。"
)

EVOLVE_FOLLOWUP_PROMPT = (
    "report_evolution 已收到。现在请只检查你刚写的事件与【本层近期历史】："
    "若其中包含对既有物体、人物、格子、关系或记忆的具体状态改变"
    "（如坍塌、损毁、荒废、草木冻死、熄灭、受伤、移动、情绪或关系变化、新出现的东西），"
    "请立即调用 apply_changes 提交对应改动；若确实没有任何实体状态变化，不要调用工具，"
    "只回复「无改动」。所有坐标使用世界坐标，既有物体用现状里的 #id 与更新后的 desc。"
    + EVOLVE_CHANGES_DOC
)


def evolve_task(lod_name: str, seed: int, scope_desc: str, local_digest: str,
                higher_digest: str, neighbor_digest: str, hour: int, day: int,
                allow_tiles: bool, elapsed_hours: int = 0, period_hours: int = 0,
                bbox: Tuple[int, int, int, int] | None = None,
                scope_history: str = "", player_digest: str = "",
                active_quest: str = "") -> str:
    tile_rule = (
        "本层允许用 tile 改动单格地形（谨慎使用，最多 1 处）。"
        if allow_tiles else "本层不要改动单格地形。"
    )
    leap = ""
    if period_hours and elapsed_hours > period_hours * 3 // 2:
        now_tick = max(0, (int(day) - 1) * 24 + int(hour))
        start_tick = max(0, now_tick - int(elapsed_hours))
        start_day = start_tick // 24 + 1
        end_day = max(1, now_tick // 24 + 1)
        days_text = f"{elapsed_hours / 24:.1f}".rstrip("0").rstrip(".")
        leap = (
            f"⚠ 本层上一次演化到现在已过去 {days_text} 天（{elapsed_hours} 小时），"
            f"从第 {start_day} 天到第 {end_day} 天。玩家不在场。请一次性推演这段时间的**累积**变化："
            "可以有多次兴衰、渐进式的恶化或恢复、人口的迁移、关系的变化；不要只描写一瞬间的小事。"
            "summary 要概括这段时期的整体走向。"
            "这段时间跨度很大，events 至少给 2 条，按时间先后**从早到晚**排列，"
            "分别落在第 "
            f"{start_day} 天到第 {end_day} 天之间的不同阶段；系统会按这个顺序分配时间戳。"
            "不要把所有事情都写成「现在」发生的，也不得提及第 "
            f"{end_day + 1} 天及以后的事。\n"
        )
    scope_line = ""
    if bbox:
        sx, sy, sw, sh = bbox
        scope_line = (f"[[SCOPE:{sx},{sy},{sw},{sh}]]\n"
                      f"本层在世界坐标中的范围：x ∈ [{sx}, {sx + sw - 1}]，"
                      f"y ∈ [{sy}, {sy + sh - 1}]。\n")
    return (
        f"[[TASK:evolve_{lod_name}]][[SEED:{seed}]]\n"
        f"{scope_line}"
        f"当前时间：第 {day} 天 第 {hour} 时。\n"
        f"{leap}"
        f"【本层对象】{scope_desc}\n"
        f"【本层往事（你此前概括的长期走向，必须承接，不得当作没发生）】{scope_history or '（还没有）'}\n"
        "【玩家边界（所有层级都必须遵守）】玩家是独立行动者，系统不会执行你虚构的玩家行为。"
        "不要替玩家做决定，不要让任何 NPC 在演化中向玩家递交、赠送、塞给或转交任何物品"
        "（包括信物、解药、钥匙、钱、食物），也不要写玩家获得、失去、接过、携带或使用某物；"
        "需要玩家亲自参与的关键交接必须留到玩家实际对话或行动时发生。\n"
        + (f"【玩家（旅人）已经完成、不可撤销的行动】{player_digest}\n"
           "这些行动已经真实发生并改变了世界状态：玩家拿走/取出的东西已经在玩家手里，不在原处；"
           "玩家牵走/交付的动物已经不在原处；玩家完成的交易已经完成。"
           "不得再写成由 NPC 刚刚抢先完成、重新找到、取出、哄回、交付或重复完成，"
           "也不能改写成由孙跛脚、何婶或其他任何 NPC 抢先重做；"
           "NPC 只能得知、看见、谈论或承接玩家行动的结果。若旧事件与玩家行动矛盾，以玩家行动为准。"
           "不要替玩家虚构上面列表之外的新动作、位置或随身物品；events 中不得描写玩家此刻正在本层"
           "收拢、携带、赶路或离开，也不得说玩家还带着已经交出/用掉的物品；"
           "玩家只能以已完成行动的结果出现在他人的叙述里。\n"
           if player_digest else "")
        + (f"【当前主线任务（玩家正在亲自处理，世界演化不得替玩家提前完成）】{active_quest}\n"
           "在玩家亲手完成该任务前，不要写出让任务核心困境自行消失或已经解决的进展"
           "（例如病人未经用药就痊愈、失踪者自行归来、债务被莫名还清）；"
           "也不得让 NPC 凭空把过关信物、解药、钥匙、线索物等任务关键物品交给玩家或说玩家已经拿到；"
           "可以维持、恶化、由旁人照料或等待，但关键转折必须留给玩家行动。\n"
           if active_quest else "")
        + f"【本层近期历史】{local_digest or '无'}\n"
        + f"【更高层级(LOD 更高)的演化结果】{higher_digest or '无'}\n"
        f"【相邻对象现状】{neighbor_digest or '无'}\n"
        "请推演本层下一个时间步的变化。只调用一次 report_evolution，不要在正文里写分析、提纲、"
        "编号列表或 Markdown；在参数里填写更新后的 summary/history/weather/events，"
        "并在 changes 数组里逐条列出本步所有具体实体状态变化（确实没有实体变化时 changes 填 []）。"
        "若系统在后续消息里要求你单独调用 apply_changes，再按同样格式提交。"
        "事件必须对应实际改动：events 里写了什么坍塌、损毁、荒废、草木冻死、熄灭、受伤、移动、"
        "情绪或关系变化、新出现的东西，changes 里就必须有对应的 object/npc/tile/relation/"
        "new_object/new_npc 条目；【本层近期历史】或本次 events 提到既有物体损毁、变形或荒废时，"
        "必须用 object 的 id 与更新后的 desc（或 destroyed:true）记录。\n"
        f"{EVOLVE_CHANGES_DOC}\n"
        "npc/memory 的 name 必须是既有 NPC 的名字，不是 id；所有 x/y 一律使用【世界坐标】，越界会被拒绝。"
        "同一人物必须始终使用既有名字，禁止改字、缩写、合并或起别名，也不要新造姓名相近的人物。"
        "【本层往事】里已经长期存在的事可以延续或变化，但不要再次写成「首次发生」「偶尔才会」。"
        "【本层近期历史】与既有事件里已经写过、并未发生实质变化的事，不要换个说法再播报一遍；"
        "没有新的实质变化时 events 留空，不要反复写同一人物还在做同一件事、同一墙皮还在剥落或"
        "同一溪冰还在增厚。\n"
        "【人物行动约束】NPC 需求里写着「处境昏睡」或状态是昏倒/昏睡/沉睡的人，此刻失去行动能力："
        "不得写他赶路、监视、搜寻、搬运、警戒、采割或发言，也不得在 changes 里移动他；"
        "只能写其昏睡、被照料、守在旁边或醒来。\n"
        "【旧危机不得复活】已经获救、已死亡或已离开的人物不得再次写成被困、遇险或重新陷入"
        "早已解决的旧危机；若要写被困者，必须是本层 NPC 现状里此刻确实处于该处境的人。"
        "既有物体或格子描述里残留的「呼救声」「拍土声」「有人还没放弃」等旧文字只是陈旧景物，"
        "若现状里没有对应人物，不得据此新编被困者、求救者或幸存者。\n"
        "【玩家（旅人）已经完成、不可撤销的行动】里已经发生的事（例如玩家已经找到走失的羊、已经取走私盐包、"
        "已经交付物品）不得再写成由 NPC 刚刚抢先完成或重复完成，只能承接其结果继续发展。\n"
        f"{tile_rule}"
        "只有改写世界法则级别的事件才用 patch 类改动（大多数时间步不要产出）。"
        "relation/memory 里的名字必须是本层或相邻对象里已有的名字；"
        "NPC 的身份字段不得更改，已死亡/已毁/已离场的对象不得当作仍在活动；"
        "描述不得与坐标地形、既有物体或此前给出的旧描述矛盾；"
        "改写旧状态时必须把旧状态一并写进新描述；"
        "专有名词只能来自世界专名表（系统消息）与本层既有名称，禁止新造未入表的术语；"
        "若剧情确实必须引入新的核心概念，最多用 glossary_add 新增 1 个。"
        "所有 summary/history/weather/era 文本、events.text 与改动里的名字、描述、备注、"
        "理由和专名解释只能使用简体中文，不得夹带任何英文单词或英文标识符（枚举字段除外）。"
    )


def dialogue_task(seed: int, npc: Dict[str, Any], world_brief: str, place: str,
                  local_events: str, history: str, player_line: str, quest: str,
                  memories: str = "", relations: str = "", npc_history: str = "",
                  stance: str = "", constraints: str = "") -> str:
    from .sim import mood_label
    mood_txt = mood_label(npc.get("mood")) or "平静"
    return (
        f"[[TASK:dialogue]][[NPC:{npc.get('name','')}]][[SEED:{seed}]]\n"
        f"你扮演 NPC「{npc.get('name','')}」，{npc.get('race','')}，{npc.get('role','')}，"
        f"性格：{npc.get('personality','')}，当前情绪：{mood_txt}"
        + (f"，当前处境：{npc.get('status')}" if npc.get("status") else "")
        + "。\n"
        + (f"你的固定外貌（不得改口、不得添加未记录的身体特征）：{npc.get('appearance')}\n"
           if npc.get("appearance") else "")
        + (f"你最近亲历过的事（与这些保持一致）：{npc_history}\n" if npc_history else "")
        + f"所处位置：{place}。世界背景：{world_brief}\n"
        f"当地近期传闻：{local_events or '无'}\n"
        f"你记得的事（这是你的长期记忆，必须与之一致，不得遗忘或否认）：{memories or '（暂无）'}\n"
        f"你的人际关系（必须保持一致，可流露态度）：{relations or '（暂无）'}\n"
        + (f"你对玩家的态度（必须严格遵守）：{stance}\n" if stance else "")
        + (f"你的身体条件（不可违反的硬约束）：{constraints}\n" if constraints else "")
        + f"你们之前的对话：\n{history or '（初次见面）'}\n"
        f"玩家说：{player_line}\n"
        f"玩家当前任务：{quest or '暂无'}\n"
        "用 NPC 的口吻在回复正文里回答（1-3 句，符合身份、性格与当地见闻，可以夹带线索或提出请求）。"
        "必须让 NPC 直接开口说出具体的话（台词用引号）；禁止写成第三人称剧情摘要"
        "（例如「他可以告诉旅人哪里……算是给了个方向」），必须实际给出方向、地名、"
        "价钱、条件或办法等具体信息，不能用「给了个方向」之类概述代替回答。"
        "回复里称呼对方用「你」或「旅人」，不要出现「玩家」这个称呼。"
        "绝不能与上述记忆、亲历之事或先前对话矛盾；不要编造未记录的外貌特征，"
        "不要给出与记录不符的人数/伤亡数字；若玩家问到你不知道的事，就承认不知道。"
        "你只能谈论本档案里真实发生过的事，不得虚构玩家做过什么、看过什么方向、说过什么话、去过哪里；"
        "也不要说破你不知道的信息。若态度是敌视/厌恶，你不可能与玩家寒暄或帮忙，"
        "回答只能是威胁、咒骂、驱赶，或直接动手。"
        "你只能开口说话，不能真的把任何物品递到玩家手里：禁止在回复正文里描写"
        "“递给你/塞给你/递过来/把某物交给对方/拿着”等已经交付物品的动作，也不能说已把某物送给对方；"
        "若要给东西，只能口头许诺或告诉对方去哪里取/怎么换，实际交付须由玩家自行行动完成。"
        "remember 只能记录谈话内容、态度或口头承诺，绝不能写成“给了旅人某物/已交付某物”之类已完成的事实；"
        "update_relation 的备注同样不得声称已交付物品。"
        "回答后用 npc_reaction 声明情绪与行动；若本次对话确有新信息，用 remember 记下（0-2 条）；"
        "关系有变化时用 update_relation；若引出任务，用 update_quest。"
        "回复正文与工具里的文本字段（记忆、备注、任务标题与概要）只能使用简体中文，"
        "不得夹带任何英文单词（枚举字段按 schema 要求填写）。"
    )


def memory_consolidate_task(seed: int, npc: Dict[str, Any], memories: str) -> str:
    return (
        f"[[TASK:memory]][[NPC:{npc.get('name','')}]][[SEED:{seed}]]\n"
        f"NPC「{npc.get('name','')}」（{npc.get('race','')}，{npc.get('role','')}）"
        f"积累了很多记忆，需要压缩成更少的条目以免遗忘。\n"
        f"现有记忆：\n{memories}\n"
        "把这些记忆合并、去重、抽象成 5-8 条长期记忆：保留对身份、立场、恩怨、承诺、"
        "重大见闻至关重要的内容，丢弃无关细节，但**不得丢掉任何冲突、承诺、债务或人名**。输出 JSON："
        '{"memories":[{"kind":"fact|promise|grudge|debt|goal|history","about":"涉及的人或地","text":"记忆"}]}'
        "about 与 text 只能使用简体中文，不得夹带任何英文单词（kind 枚举除外）。"
    )


def story_task(seed: int, player_brief: str, world_brief: str, recent: str,
               current: str, saga: str = "", world_events: str = "",
               geography: str = "", roster: str = "", feedback: str = "") -> str:
    retry = ""
    if feedback:
        retry = (
            f"【上一次输出的问题】{feedback}\n"
            "请修正这些问题并重新提交；所有 refs 的名字必须能在名录中找到，"
            "或由 ensure_entity 明确物化。\n"
        )
    return (
        f"[[TASK:story]][[SEED:{seed}]]\n"
        f"{player_brief}\n世界背景：{world_brief}\n"
        f"【当前地理与周边（任务中的方位、地名必须与此完全一致）】\n{geography or '（无）'}\n"
        f"【本地名录（可引用的真实人物/物体/地名）】\n{roster or '（无）'}\n"
        f"最近发生的事：{recent or '无'}\n"
        f"世界/区域层面的动向：{world_events or '无'}\n"
        f"玩家已经经历过的事件线（必须与之一致，可以承接或收束，不得当作没发生过）：\n{saga or '（还没有）'}\n"
        f"上一个任务：{current or '无'}\n"
        f"{retry}"
        "请设计接下来推动故事的一条任务线，直接调用 propose_quest 提交。"
        "工具参数必须是一个 JSON 对象，明确填写非空的 title、summary、objective、stakes、hint，"
        "并用 refs 数组列出实际引用的实体；不要只输出一段剧情正文，也不要把数组直接当作参数。"
        "正文 content 可留空或只写一句引子，不要长篇散文。\n"
        "任务线要与当前地理、世界大势或当地传闻挂钩，规模可完成（数分钟到十几分钟）。"
        "如果上一条线索未完成，应当推进它而不是凭空另起炉灶。"
        "引用名录中的人物时必须逐字使用名录里的完整姓名，同一人物前后称呼一致，"
        "禁止改字、缩写、合并或另起别名（例如不得把名录里的「常六」写成别的名字），"
        "也不要引入与名录人物姓名相近的新角色。"
        "已经发生过的事件可以延续或再次发生，但不得把既有事实写成从未发生过的「首次」，"
        "也不要与【最近发生的事】或【玩家已经经历过的事件线】矛盾。"
        "名录里的人物当前状态与近况是此刻的事实；如果地理概要、节点摘要或旧事件提到某人"
        "「被困/失踪/待救」而其人物状态显示已获救、已脱险或已死亡，必须以后者为准，"
        "不得再设计让玩家去救已经获救的人、寻找已经找回的人或重做已经完成的事。"
        "禁止写与【当前地理与周边】矛盾的方位或地名；故事中的地名、人物、物体必须来自上面的名录、世界背景，"
        "或属于 ensure_entity。\n"
        "专有名词只能使用世界专名表与本任务名录里已有的词汇，禁止新造未入表的术语或堆砌生造词根。\n"
        "refs 必须列出故事实际引用的每个实体（kind 取 npc|nation|object|place|zone|chunk），"
        "name 必须与名录或地名完全一致，不得编造。"
        "如果剧情必须出现一位名录里没有的新人物，只能把它写进 ensure_entity（最多 2 项，"
        "kind 填 npc），系统会在玩家附近把人物真实生成到世界里，并在 refs 中以 kind=npc 引用同名；"
        "不得虚构未落地的角色。"
        "如果剧情必须出现名录里没有的建筑、棚屋、哨卡、器物或地点标识，也必须写进 ensure_entity，"
        "但 kind 必须填 object，用 desc 描写外观与用途，并在 refs 中以 kind=object 引用同名；"
        "绝不能把地点、建筑或器物当作人物写成 kind=npc，也不得给它们编造 race 或 personality。\n"
        "title、summary、objective、stakes、hint 以及 ensure_entity 中的人物文本"
        "只能使用简体中文，不得夹带任何英文单词（枚举字段 ensure_entity.kind、refs.kind 除外）。"
        "故事面向主角本人叙述，一律用「你」或主角姓名指代主角，禁止在 title、summary、"
        "objective、stakes、hint 或人物文本中出现「玩家」二字。"
    )


EFFECT_OPS_DOC = (
    f"可用效果（effects 数组，最多 8 条，坐标为世界坐标，且必须在玩家 {MAX_REACH} 格内或省略 x/y 表示脚下/相对；"
    "x 向东增大、y 向南增大，往北 y 减小、往南 y 增大）：\n"
    '{"op":"set_tile","x":..,"y":..,"terrain":"地形名","name":"短名","desc":"描述"}  改一格地形。'
    '注意 cave、building、mountain、forest、lava、water 都是会挡住通行的实心地形；'
    '要开出人能走进去的坑道口/豁口/入口，地形请用 road、ruins、hill、grass、sand 等可通行地形，'
    '不要把可通行格设成 cave（cave 是实心岩体，会挡住去路）\n'
    '{"op":"create_object","x":..,"y":..,"kind":"rock|ruin|plant|water|building|ore|item|track|altar|creature|fire",'
    '"name":"名称","desc":"描述","solid":true或false（可通行的入口/路标/残迹设false，挡路的石墙/碑设true）}\n'
    '{"op":"destroy_object","id":整数,"desc":"如何被毁"}  摧毁附近物体（id 见【附近物体】）\n'
    '{"op":"update_object","id":整数,"desc":"变化后的现状","solid":可选true或false}  更新既有物体的外观/现状'
    '（擦去积雪露出刻痕、打开暗格、推正石头等；id 见【附近物体】）；'
    '若物体所在格地形本身是 mountain/cave 等实心地形，单改物体（含 solid:false）不会让路可走，'
    '要清开通道必须同时对那一格调用 set_tile 改成可通行地形\n'
    '{"op":"move_object","id":整数,"x":..,"y":..,"dx":..,"dy":..}  把附近的物体或生物移到另一格'
    f'（牵羊、搬箱子、推车等；目标格必须可通行且距玩家≤{MAX_REACH}）\n'
    '{"op":"create_npc","x":..,"y":..,"name":"人名","race":"民族","role":"身份",'
    '"personality":"性格","appearance":"外貌"}\n'
    '{"op":"move_player","dx":..,"dy":..}  或绝对 x/y；必须可通行\n'
    '{"op":"damage_player","amount":1-50}{"op":"heal_player","amount":1-50}\n'
    '{"op":"damage_npc","npc":"名字","amount":1-50}{"op":"heal_npc","npc":"名字","amount":1-50}\n'
    '{"op":"grant","item":"物品名","qty":1-20}  只改变玩家自己的背包；qty 为负数（如 -2）表示从玩家背包交出/消耗该物品。'
    '物品名写「金币」「铜钱」「银两」等纯货币时，直接增减玩家的金币栏而不是放进背包；金币不足时负 qty 会被拒绝。'
    '把物品送给 NPC 时只需用负数扣掉玩家背包并另写 event/relation，不要把同一物品再用正数加回玩家\n'
    '{"op":"set_npc","name":"名字","hostile":0或1,"mood":"情绪","status":"不超过24字的当前处境",'
    '"anger":0-100,"morale":0-100,"hunger":0-100,"fatigue":0-100,"hp":整数,'
    '"relation_value":-5到5,"relation_kind":"死敌|相识|盟友","note":"本次变化的原因或经过"}  '
    '改变某人的处境/情绪/需求/伤势；处境变化时 status 与 note 一并填写\n'
    '{"op":"set_weather","text":"天气"}\n'
    '{"op":"event","kind":"discovery|conflict|magic|economy|weather","text":"发生了什么"}'
    '（只能记录本次动作真实造成的结果；不要写入时间跳跃、过了多年/百年、季节轮转百次这类未真实推进的时间线）\n'
    '{"op":"complete_quest","text":"如何完成的（可选）"}  仅当玩家本次行动真正完成了当前任务目标时调用，'
    '用于把当前任务标记为完成\n'
    '{"op":"memory","npc":"名字","kind":"fact|promise|grudge|debt|goal","about":"人或地","text":"记住的事"}\n'
    '{"op":"relation","a_kind":"npc|nation|player","a_name":"..","b_kind":"npc|nation|player","b_name":"..",'
    '"kind":"盟友|敌对|债主|亲属|师徒","value":-5到5,"note":"原因"}  与玩家的关系把 player 作为一端即可\n'
    "以下效果会改变**游戏程序本身**（世界级能力，慎用，必须有剧情依据）：\n"
    '{"op":"rule","key":"规则名","value":值,"reason":"为什么世界规则变了"}\n'
    '{"op":"hook","hook":"钩子名","expr":"lambda ctx: ...","reason":"..."}\n'
    '{"op":"code","source":"python 代码","reason":"..."}  用沙箱代码修改游戏行为\n'
)

DYNAMIC_RULE_DOC = (
    "\n【动态规则 define_rule（现场写仿真代码，让规则从此自动生效）】\n"
    "用途：玩家要求某种持续/反复自动发生的效果（每走一步得金币、走过雪地就融化成草地、"
    "交谈后对方好感上升、每小时恢复生命、每次动作后触发某事等）时，用 define_rule 提交 "
    "name（规则名）、trigger（move=成功移动后 / tick=时间推进后 / talk=对话结束后 / action=自由动作生效后）、"
    "description（中文说明）、code（沙箱代码）、reason。\n"
    "code 必须定义 def rule(ctx): 并 return 效果字典列表（最多4条）；只读 ctx，由引擎校验并执行。\n"
    "ctx 字段：ctx['event']触发名；ctx['tick']总小时；ctx['day']、ctx['hour']；"
    "ctx['player']{name,x,y,hp,hp_max,level,gold,inventory}；"
    "ctx['tile']{terrain,name,desc}；"
    "ctx['near_npcs']=[{name,role,mood,status,hp,x,y,relation}]；"
    "ctx['near_objects']=[{id,name,kind,x,y,solid}]；"
    "tick 事件有 ctx['hours']；move 事件有 ctx['from_x'],ctx['from_y']；"
    "talk 事件有 ctx['npc']{name,role,mood,status,relation}、ctx['line']、ctx['reply']；"
    "action 事件有 ctx['intent']。\n"
    "规则可返回的效果 op（仅这些）：grant、damage_player、heal_player、damage_npc、heal_npc、"
    "set_npc、relation、memory、set_weather、event、create_object、update_object、destroy_object、"
    "set_tile、move_object；字段同效果文档。不能返回 rule/hook/code，不能改时间，不能改玩家位置。\n"
    "沙箱限制：允许赋值/if/for/def/return；禁止 import、while、class、try、raise、.append()；"
    "列表请用 out = out + [x] 或直接 return [ {...}, {...} ]。\n"
    "示例1（每走一步获得1枚金币）：\n"
    '  def rule(ctx):\n      return [{"op": "grant", "item": "金币", "qty": 1}]\n'
    "示例2（走到雪地时把脚下雪融成草地）：\n"
    "  def rule(ctx):\n"
    "      t = ctx['tile']\n"
    "      if t['terrain'] == 'snow':\n"
    "          return [{\"op\": \"set_tile\", \"x\": ctx['player']['x'], \"y\": ctx['player']['y'], "
    "\"terrain\": \"grass\", \"name\": \"融雪草地\", \"desc\": \"积雪化开，露出青草\"}]\n"
    "      return []\n"
    "示例3（每次交谈后对方心情变好、好感+5）：\n"
    "  def rule(ctx):\n"
    "      n = ctx['npc']\n"
    "      p = ctx['player']\n"
    "      return [\n"
    "          {\"op\": \"set_npc\", \"name\": n['name'], \"mood\": \"开心\", "
    "\"status\": \"心情愉快\", \"note\": \"被你的话语打动\"},\n"
    "          {\"op\": \"relation\", \"a_kind\": \"npc\", \"a_name\": n['name'], "
    "\"b_kind\": \"player\", \"b_name\": p['name'], \"kind\": \"盟友\", \"value\": 5, "
    "\"note\": \"被你的话语打动\"},\n"
    "      ]\n"
    "某个持续规则不再需要时用 remove_rule(name=规则名) 解除；同名 define_rule 会覆盖旧规则。\n"
)

RULE_DOC = (
    "可改规则（rule 的 key）：npc_speech_max_chars(int，NPC 每句话最多多少字，0=不限)；"
    "move_cost_hours(int 0-48)；damage_multiplier/heal_multiplier(float 0-20)；"
    "extra_passable_terrain/extra_solid_terrain(list[str] 地形名)；"
    "forbidden_words(list[str])；evolution_bias(str，世界走向指令)；action_cost_multiplier(float)。"
)

_SANDBOX_DOC = (
    "沙箱代码（op=code）允许：赋值、if、for、def、lambda、返回；"
    "不允许 import、while、with、class、global、try、删文件；"
    "不许访问任何下划线开头的属性，不许下标以外的 api 属性访问；"
    "整数常量上限 1e6，禁用 **。\n"
    "代码里可用的东西：api['set_rule'](key,value)、api['add_hook'](hook, fn)、"
    "api['register_action'](spec)、api['log'](msg)、api['rules']（规则字典）、"
    "以及 len/int/str/min/max/sum/sorted 等纯函数。\n"
    "示例：邪恶魔法师让所有人说话不超过 12 字 ——\n"
    '  api["set_rule"]("npc_speech_max_chars", 12)\n'
    "示例：夜间森林可以被穿行 ——\n"
    '  api["add_hook"]("can_enter", lambda ctx: True if ctx["terrain"] == "forest" else None)\n'
)


def action_task(seed: int, intent: str, player_brief: str, scene: str, inventory: str,
                world_brief: str, rules_digest: str, hooks_doc: str, ops_doc: str,
                rule_doc: str, learned: str, max_hours: int) -> str:
    return (
        f"[[TASK:action]][[SEED:{seed}]]\n"
        "你在把玩家的自由文本意图翻译成行动。你既是叙事者也是这个世界的程序员。\n"
        f"玩家：{player_brief}；背包：{inventory}\n"
        f"【现场】\n{scene}\n"
        f"世界背景：{world_brief}\n"
        f"当前已被改写的世界规则：{rules_digest}\n"
        f"已存在的钩子：{hooks_doc}\n"
        f"已学会的动作：{learned or '（无）'}\n"
        f"玩家想做：{intent}\n"
        "要求：\n"
        "1) 先判断可行性：物理上不可能（如凭空飞行、隔空取物、穿越到现实世界）时，"
        "不要调用效果工具，只在回复正文里用一两句话说明为什么做不到。\n"
        f"2) 可行时，用提供的工具并行表达结果（改地形/生成或摧毁/移动物体/生成人物/移动玩家/物品/事件/规则或代码补丁等），"
        f"并给出第二人称叙事正文（40-100字）；用 set_cost_hours 声明本次动作耗时（>=0，<={max_hours}）。"
        "不要只写空话不做效果；叙事里声称发生的移动、出现、获得、交出、摧毁、完成任务，都必须有对应的效果工具调用。"
        f"真实时间只会推进 {max_hours} 小时以内：不得在叙事或 event 里声称时间跳跃、一觉过了多年/百年/万年、"
        "季节轮转百次或穿越到未来；做不到的时间流逝就直接说明做不到，不要用虚假事件伪造时间线。"
        "叙事与工具调用必须一致：不得一边在正文里说天地法则/世界规则没有被改写，"
        "一边又调用 apply_rule/apply_code 真正改写规则；若法则并未改写就不要调用它们，"
        "若调用了就必须如实叙述法则已经改写。\n"
        "2.1) 坐标方向：x 向东增大、y 向南增大；往北 y 减小、往南 y 增大。"
        f"效果坐标必须与叙事里的方位一致，且都在玩家 {MAX_REACH} 格内"
        f"（相对偏移 dx/dy 范围 -{MAX_REACH}..{MAX_REACH}）；"
        "手里拿着的东西/走失的动物等既有物体用 move_object 移动，不要凭空再生成一只；"
        "相反，想在附近变出原场景里没有的新物件（如界石、铁钎、碎石堆），必须用 create_object，"
        "不能把远处的既有物体 move_object 挪过来充数。\n"
        "2.1.1) 清理堵住的豁口/入口/坑道/岩壁时，必须用 set_tile 把真正挡路的那一格"
        "（见【阻挡方向】的坐标与【附近物体】所在坐标）改成可通行地形"
        "（road、ruins、hill、grass 等，不要用会阻挡通行的 cave）；"
        "若挡路物体所在格本身是 mountain/cave 等实心地形，单靠 update_object(solid:false) "
        "仍然走不过去，必须对同一坐标调用 set_tile 改成可通行地形。"
        "若要清出一条能走到某处的通路，必须把从玩家所在格到目标方向之间连续挡路的每一格"
        "都分别调用 set_tile 清成可通行地形；只清一格、或清在别处而中间还隔着岩壁，都不算通路，"
        "叙事里也不能说「清出一条可通行的路」。"
        "不要用 update_object 把旁边无关的工具、石头等物体改写成碎石堆或别的东西来冒充通路已清开；"
        "update_object 只能描述该物体自身真实的状态变化，保持其名称与身份一致。\n"
        "2.2) 背包与物品状态必须真实变化：把地上的物品收进背包/拿走，用 grant（正 qty，物品名照抄）"
        "并用 destroy_object 清掉原地旧物；把背包里的某物消耗、交出、加工或转化成新物品（如把受潮的盐烘干、"
        "把生肉烤熟、把材料做成工具），必须用 grant 负数扣掉旧物品并用 grant 正数放入新物品（物品名与背包里的"
        "原名一致；例如把 X 变成 Y 要同时调用两次 world_misc：{op:'grant',item:'X',qty:-1} 与 "
        "{op:'grant',item:'Y',qty:1}，只给 Y 不扣 X 是错误，旧物会留在背包里）；只是移动位置用 move_object。"
        "把物品送给 NPC 时只用负数扣减玩家背包即可，不要再给同一物品加正数，也不要指望 world_misc 的 "
        "name/npc 字段能把物品转进 NPC 背包（NPC 没有背包）。"
        "绝不能只 create_object + event 就宣称某物已经收走、烘干或变了样。\n"
        "2.3) 叙事正文即使调用了工具也必须写满 40-100 字，不得留空或只写「你照做了」；"
        "没有对应效果的变化不要在叙事里写成已经发生。\n"
        "3) 若这是一个值得反复使用的通用动作，用 register_action 登记（同时给出本次效果工具）；"
        "一次性动作（第一次发现/取出/加工某物、交付任务物品）不要登记。\n"
        "4) 改变世界运作方式时：只调内置数值旋钮（饥饿/疲惫速率、移动耗时、伤害倍率、"
        "禁词、额外可通行地形等）用 apply_rule；玩家想要任意新的持续效果（每走一步掉金币、"
        "脚下雪融化、对话后好感变化、每小时回血、每次动作触发某事等）优先用 define_rule "
        "现场写动态规则；不再需要的动态规则用 remove_rule 解除。只有动态规则表达不了、"
        "确实需要改动引擎内部钩子时才用 apply_code。任何规则改写都必须给出理由，且叙事必须"
        "如实描述实际结果。\n"
        + DYNAMIC_RULE_DOC +
        "4.1) 编写动态规则时如果玩家要求本身不可能（例如让时间倒流、回到过去、凭空改写已发生"
        "的事），不要注册虚假规则；动态规则只能改变未来事件的结果，不能篡改已经流逝的时间。\n"
        "5) 所有自然语言字段（name/title/desc/detail/text/status/note/reason 等）"
        "和叙事正文只能使用简体中文，不得夹带任何英文单词、英文标识符或英文状态名；"
        "register_action.name 是唯一例外，可用英文或拼音短名。\n"
        "6) 叙事正文只写玩家能直接看到、听到或感受到的故事画面与结果，直接从动作和结果写起；"
        "不要输出分析过程、可行性判断、规则说明、注释、Markdown 标记（如 **、#、```）、"
        "清单或向系统/玩家征求确认的元话语；也不要写「我先来确认一下」「让我看看」「我需要判断」"
        "「我先处理这次行动的各个效果」「让某人带路，同时移动玩家并生成某物」这类思考、计划或"
        "调用效果工具的过程；叙事正文只写玩家最终看到、听到和经历的结果，用第二人称「你」，"
        "不得出现「玩家」二字、坐标或 dx/dy 偏移、修正方案/重新审视之类的分析文字。"
        "不可行时直接用一句符合世界口吻的话说明失败原因。"
    )


def narrate_task(seed: int, world_brief: str, facts: str) -> str:
    return (
        f"[[TASK:narrate]][[SEED:{seed}]]\n"
        "下面是这个世界刚刚发生的**结构化事实**（由模拟器产出，不含文字描述）。"
        "请把它们写成编年史条目：第三人称、符合世界观与语言风格、"
        "保留全部事实与数值，不要新增未给出的事件、人物或动机。\n"
        "硬性要求：只能使用简体中文，不得夹带任何英文单词、英文标识符或英文状态名；"
        "每条 text 20-50 字。对每条事实调用一次 narrate_fact，"
        "fact_id 填行首编号，text 填编年史记录。\n"
        "纪年要求：事实行首的「第X天HH时」只是当前纪元内的第几天，绝不能把天数当成公元年份；"
        "若写年份只能写世界背景中纪元名加「元年」，或直接省略年份，"
        "严禁自编「〈纪元〉九年」这类与天数冲突的年份。\n"
        "事实里的内部编号、层级、ID 只是系统字段，不得写进正文（例如不要写「编号十五」"
        "「编号十八」或任何编号）；只用人物、地点与动作本身来叙述。\n"
        f"世界背景：{world_brief}\n"
        f"事实：\n{facts}"
    )


def audit_task(seed: int, material: str) -> str:
    return (
        f"[[TASK:audit]][[SEED:{seed}]]\n"
        "你是这个开放世界的一致性审计员。下面是同一个世界里的一份档案，包含："
        "玩家离开某地前后的物体与人物状态、按时间排列的事件流水、NPC 的长期记忆、"
        "人物之间的关系边、以及历次任务线。\n"
        "请找出其中**真正的问题**，只报告有证据的矛盾：\n"
        "A. 逻辑矛盾（同一实体前后状态冲突、已经死亡/被毁的东西又出现、位置瞬移、"
        "数值越界、时间倒流）\n"
        "B. 失忆（NPC 或任务线遗忘了先前已确立的事实、承诺、恩怨、人物）\n"
        "C. 与历史冲突（新描述与既有事件/设定/身份不一致）\n"
        "D. 世界停滞（某地在很长时间里毫无变化，却又与上层大事并存）\n"
        "没有把握的就不要报。输出 JSON："
        '{"contradictions":[{"category":"A|B|C|D","where":"涉及对象/地点","issue":"问题(30-60字)",'
        '"evidence":"档案中的依据(30-60字)","severity":"high|medium|low"}],'
        '"verdict":"整体一致性评价(40-80字)"}\n'
        "档案：\n" + material
    )


def flavor_task(seed: int, attacker: str, defender: str, result: str, place: str) -> str:
    return (
        f"[[TASK:flavor]][[SEED:{seed}]]\n"
        f"{place} 中，{attacker} 对 {defender} 发起攻击，结果：{result}。\n"
        "用一句 15-30 字的战报描写，只写画面，不要数值，只能使用简体中文，不得夹带英文单词。"
        '输出 JSON：{"text":"..."}'
    )


# ---------------------------------------------------------------- helpers

def _dominant(node: Dict[str, Any]) -> str:
    from .terrain import normalize

    mix = (node.get("data") or {}).get("biome_mix") or []
    best, best_w = "grass", -1.0
    for entry in mix:
        try:
            name, weight = entry[0], float(entry[1])
        except (IndexError, TypeError, ValueError):
            continue
        if weight > best_w:
            best, best_w = normalize(str(name)), weight
    return best


def digest_nations(nations: Sequence[Dict[str, Any]]) -> str:
    return "｜".join(f"{n['name']}({n.get('tech','')}/{n.get('magic','')})" for n in nations[:6])


def digest_events(events: Sequence[Dict[str, Any]], limit: int = 8) -> str:
    return "；".join(str(e.get("summary", ""))[:60] for e in events[:limit])


def digest_objects(objects: Sequence[Dict[str, Any]], limit: int = 12) -> str:
    return "；".join(f"[{o.get('x')},{o.get('y')}]{o.get('name','')}({o.get('kind','')})"
                     for o in objects[:limit])


def digest_npcs(npcs: Sequence[Dict[str, Any]], limit: int = 10) -> str:
    from .sim import mood_label
    return "；".join(f"[{n.get('x')},{n.get('y')}]{n.get('name','')}({n.get('role','')},"
                     f"{mood_label(n.get('mood'))},HP{n.get('hp')})" for n in npcs[:limit])


_ACTION_ZH = {
    "collapsed": "力竭昏倒", "recovered": "醒来", "ate": "进食", "foraged": "采集",
    "died": "死亡", "turned_hostile": "暴怒敌视", "calmed_down": "冷静下来",
    "grudge_faded": "释怀", "demoralized": "意志崩溃", "hp_changed": "身体有变化",
    "burned_out": "熄灭", "spoiled": "腐坏", "transformed": "发生变化",
    "destroyed": "被毁", "generated": "生成", "world_created": "世界诞生",
    "quest_started": "任务开始", "killed": "被杀", "witnessed_kill": "目击凶案",
    "attacked": "遭到袭击", "killed_me": "被人杀害", "morale_gain": "士气振作",
    "wary": "警觉起来", "morale_drop": "士气受挫",
}
_CAUSE_ZH = {
    "hunger": "饥饿", "fatigue": "疲惫", "anger": "愤怒", "starvation": "饿死",
    "rest": "休息", "forage": "采集", "eat": "进食",
    "witnessed_kill": "目击凶案", "rival_died": "宿敌死亡",
}
_FACT_FIELD_ZH = {
    "actor": "人物", "actor_id": "编号", "target": "对象", "target_id": "对象编号",
    "cause": "原因", "into": "变为", "by": "加害者", "damage": "伤害", "hp": "生命",
    "note": "备注", "quest": "任务", "name": "名称", "era": "纪元", "morale": "士气",
    "kind": "类别", "value": "数值", "action": "动作", "terrain": "地形",
    "killer": "凶手", "victim": "死者", "victim_id": "死者编号", "lod": "层级",
    "attacker": "攻击者", "relation": "关系", "stance": "态度",
}
# Database primary keys / engine bookkeeping never belong in narratable prose;
# dumping them as "编号=15" made the narrator write "编号十五，神志渐清".
_FACT_INTERNAL_FIELDS = frozenset({
    "actor_id", "target_id", "victim_id", "killer_id", "attacker_id",
    "npc_id", "object_id", "node_id", "world_id", "lod",
})
_RELATION_VALUE_ZH = {
    "friend": "朋友", "rival": "仇敌", "stranger": "陌生人",
    "ally": "盟友", "hostile": "敌对", "neutral": "中立",
}
_STANCE_ZH = {
    "hostile": "敌视", "pleased": "快意", "wary": "戒备", "neutral": "中立",
    "friend": "亲近",
}
_MEMORY_ACTION_ZH = {
    "attacked": "遭到袭击", "killed_me": "被人杀害", "witnessed_kill": "目击凶案",
    "killed": "目击死亡", "turned_hostile": "与人反目", "calmed_down": "平息怒气",
}


def engine_memory_to_chinese(text: str) -> str:
    """Render an engine-structured ``action=... key=value`` memory in Chinese.

    The simulation writes compact ASCII facts (``action=attacked attacker=旅人
    damage=5``) so the engine stays deterministic.  Those rows used to be
    injected verbatim into NPC dialogue prompts and audit material, where the
    model could echo ``action=``/``stranger`` back into prose.  This keeps the
    storage format untouched while giving every reader a pure-Chinese sentence.
    """
    from .tokens import strip_english

    raw = str(text or "").strip()
    if not raw.startswith("action="):
        return raw
    data: Dict[str, str] = {}
    for token in raw.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key and value:
            data[key.strip()] = value.strip()
    action = data.pop("action", "")
    if not action:
        return raw
    parts: List[str] = []
    for key, value in data.items():
        if key == "relation":
            shown = _RELATION_VALUE_ZH.get(value, "有来往")
        elif key == "stance":
            shown = _STANCE_ZH.get(value, "保持戒备")
        elif key == "cause":
            shown = _CAUSE_ZH.get(value, "事出有因")
        elif key == "damage":
            shown = f"{value}点"
        else:
            shown = value
        label = _FACT_FIELD_ZH.get(key, "细节")
        parts.append(f"{label} {shown}")
    label = _MEMORY_ACTION_ZH.get(action, "经历变故")
    line = label + ("：" + "，".join(parts) if parts else "")
    return strip_english(line).strip() or "经历了一件事"


def fact_to_chinese(ev: Dict[str, Any]) -> str:
    """Render one structured engine fact as a pure-Chinese line for the narrator.

    The narrator prompt used to embed raw ``json.dumps(data)`` (`{"action":
    "collapsed", "cause": "fatigue"}`), which primed the model to echo English
    tokens like "collapse 于地" back into the chronicle.
    """
    data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
    tick = int(ev.get("tick") or 0)
    day, hour = tick // 24 + 1, tick % 24
    action = str(data.get("action") or ev.get("kind") or "事件")
    parts: List[str] = []
    for key, value in data.items():
        if key == "action" or key in _FACT_INTERNAL_FIELDS or value in (None, "", [], {}):
            continue
        label = _FACT_FIELD_ZH.get(key, "细节")
        if key == "cause":
            value = _CAUSE_ZH.get(str(value), str(value))
        elif key == "terrain":
            value = TERRAIN.get(str(value), ("", "", "野外"))[2]
        elif key == "stance":
            value = _STANCE_ZH.get(str(value), str(value))
        elif key == "relation":
            value = _RELATION_VALUE_ZH.get(str(value), str(value))
        elif isinstance(value, str):
            value = _ACTION_ZH.get(value, _CAUSE_ZH.get(value, value))
        parts.append(f"{label} {value}")
    body = act = _ACTION_ZH.get(action, "事件")
    if parts:
        body = act + "：" + "，".join(parts)
    return f"第{day}天{hour:02d}时 {body}"


def digest_tiles(tiles: Sequence[Dict[str, Any]], limit: int = 24) -> str:
    return "；".join(f"[{t.get('x')},{t.get('y')}]{t.get('terrain','')}" for t in tiles[:limit])


# --------------------------------------------------- legacy JSON fallback hints
_LEGACY_EVOLVE_HINT = (
    '{"summary":"更新后的本层概要(30-80字)","history":"更新后的本层往事摘要(60-150字)",'
    '"weather":"天气(可为空)","era":"仅世界层可选","events":[{"kind":"politics|economy|magic|weather|wildlife|conflict|discovery","text":"事件(20-50字)"}],'
    '"changes":[{"type":"new_object","x":整数,"y":整数,"kind":"物体类型","name":"名称","desc":"描述"},'
    '{"type":"new_npc","x":整数,"y":整数,"name":"人名","race":"民族","role":"身份","personality":"性格"},'
    '{"type":"npc","name":"已有NPC名","hp_delta":整数,"move":[dx,dy],"mood":"平静|喜悦|愤怒|饥饿|疲惫|虚弱|绝望|警惕|焦虑|坚定|安心","status":"处境","note":"发生了什么"},'
    '{"type":"object","id":整数,"destroyed":true},'
    '{"type":"tile","x":整数,"y":整数,"terrain":"地形名","desc":"变化描述"},'
    '{"type":"relation","a_kind":"nation|npc","a_name":"名字","b_kind":"nation|npc","b_name":"名字","kind":"盟友|敌对|贸易|债主|亲属|师徒|世仇","value":-5到5,"note":"原因"},'
    '{"type":"memory","name":"NPC名","kind":"fact|promise|grudge|debt|goal","text":"会记住的事"},'
    '{"type":"patch","patch_kind":"rule|hook|code","key":"规则名","value":值,"hook":"钩子名","expr":"lambda ctx: ...","source":"python代码","reason":"为什么"}]}'
)

_LEGACY_DIALOGUE_HINT = (
    '{"reply":"NPC说的话","mood":"回答后NPC的情绪","action":"none|quest|trade|attack|info",'
    '"action_data":{"quest_title":"当 action=quest 时给出","quest_summary":"任务概要"},'
    '"memories":[{"kind":"fact|promise|grudge|debt|goal","about":"涉及的人或地","text":"会记住的新事"}],'
    '"relation_changes":[{"kind":"盟友|敌对|债主|亲属|师徒","value":-5到5,"note":"为什么"}]}'
)

_LEGACY_STORY_HINT = (
    '{"title":"任务名(4-10字)","summary":"任务背景(40-80字)","objective":"你要做什么(20-40字)",'
    '"stakes":"失败后果(15-30字)","hint":"去哪找线索(15-30字)",'
    '"refs":[{"kind":"npc|nation|object|place|zone|chunk","name":"..."}],'
    '"ensure_entity":[{"kind":"npc或object","name":"新人物或建筑器物名","race":"仅npc：民族",'
    '"role":"身份","personality":"仅npc：性格","appearance":"仅npc：外貌",'
    '"desc":"仅object：外观与用途","dx":0,"dy":1}]}'
)


def legacy_hint(task: str) -> str:
    """Compact compatibility appendix, only appended when tools are unavailable.

    Primary prompts no longer carry handwritten JSON protocols; this keeps the
    one-version JSON fallback working for backends that reject tool calls.
    """
    t = str(task or "")
    if t == "action":
        return (
            "\n\n【兼容模式】当前后端不支持工具调用，请只输出一个 JSON 对象："
            '{"feasible":true|false,"action":"短名","narrative":"发生什么(40-100字，第二人称)",'
            '"cost_hours":整数,"effects":[...],"new_action":{"name":"..","title":"..","description":"..","cost_hours":整数,"effects":[...]},'
            '"patch":{"kind":"code|rule|hook","source":"python代码","key":"规则名","value":值,"hook":"钩子名","expr":"lambda ctx: ...","reason":"为什么世界规则被改写"},'
            '"action_result":"一句话结果摘要"}'
            "new_action 与 patch 都可省略。\n" + EFFECT_OPS_DOC + RULE_DOC + _SANDBOX_DOC
        )
    if t.startswith("evolve"):
        return ("\n\n【兼容模式】当前后端不支持工具调用，请只输出一个 JSON 对象：" + _LEGACY_EVOLVE_HINT)
    if t == "dialogue":
        return ("\n\n【兼容模式】当前后端不支持工具调用，请只输出一个 JSON 对象：" + _LEGACY_DIALOGUE_HINT)
    if t == "story":
        return ("\n\n【兼容模式】当前后端不支持工具调用，请只输出一个 JSON 对象：" + _LEGACY_STORY_HINT)
    if t == "narrate":
        return ('\n\n【兼容模式】当前后端不支持工具调用，请只输出一个 JSON 对象：'
                '{"lines":[{"i":行首序号,"text":"一条20-50字的编年史记录"}]}')
    return ""
