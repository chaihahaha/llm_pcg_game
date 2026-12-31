"""Prompt construction.

Rule 1: the system prompt is byte-identical for every call -> llama.cpp prompt
cache is reused across the whole session.
Rule 2: every prompt carries a machine hint ``[[TASK:x]]`` and ``[[SEED:n]]``
so the MockBackend can stand in for the real model.
Rule 3: prompts never contain raw world state, only bounded digests.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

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


def chunk_task(seed: int, zone: Dict[str, Any], cx: int, cy: int, size: int) -> str:
    feats = "；".join(f"{f.get('name','')}" for f in (zone.get("data", {}).get("features") or [])[:3])
    maxc = size - 1
    return (
        f"[[TASK:chunk]][[BIOME:{_dominant(zone)}]][[SEED:{seed}]]\n"
        f"父级子区域「{zone.get('name','')}」概要：{str(zone.get('summary',''))[:120]}\n"
        f"附近地名：{feats or '无'}\n"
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
                scope_history: str = "") -> str:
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
        f"【本层近期历史】{local_digest or '无'}\n"
        f"【更高层级(LOD 更高)的演化结果】{higher_digest or '无'}\n"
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
        "必须与更高层级的历史走向自洽，变化要小而具体、避免每步剧变。\n"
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
        "绝不能与上述记忆、亲历之事或先前对话矛盾；不要编造未记录的外貌特征，"
        "不要给出与记录不符的人数/伤亡数字；若玩家问到你不知道的事，就承认不知道。"
        "你只能谈论本档案里真实发生过的事，不得虚构玩家做过什么、看过什么方向、说过什么话、去过哪里；"
        "也不要说破你不知道的信息。若态度是敌视/厌恶，你不可能与玩家寒暄或帮忙，"
        "回答只能是威胁、咒骂、驱赶，或直接动手。"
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
        "禁止写与【当前地理与周边】矛盾的方位或地名；故事中的地名、人物、物体必须来自上面的名录、世界背景，"
        "或属于 ensure_entity。\n"
        "专有名词只能使用世界专名表与本任务名录里已有的词汇，禁止新造未入表的术语或堆砌生造词根。\n"
        "refs 必须列出故事实际引用的每个实体（kind 取 npc|nation|object|place|zone|chunk），"
        "name 必须与名录或地名完全一致，不得编造。"
        "如果剧情必须出现一位名录里没有的新人物，只能把它写进 ensure_entity（最多 2 位，"
        "系统会在玩家附近把它真实生成到世界里），并在 refs 中以 kind=npc 引用同名；"
        "不得虚构未落地的角色。"
        "title、summary、objective、stakes、hint 以及 ensure_entity 中的人物文本"
        "只能使用简体中文，不得夹带任何英文单词（枚举字段与 refs.kind 除外）。"
    )


EFFECT_OPS_DOC = (
    "可用效果（effects 数组，最多 8 条，坐标为世界坐标，且必须在玩家 3 格内或省略 x/y 表示脚下/相对）：\n"
    '{"op":"set_tile","x":..,"y":..,"terrain":"地形名","name":"短名","desc":"描述"}  改一格地形\n'
    '{"op":"create_object","x":..,"y":..,"kind":"rock|ruin|plant|water|building|ore|item|track|altar",'
    '"name":"名称","desc":"描述","solid":0或1}\n'
    '{"op":"destroy_object","id":整数,"desc":"如何被毁"}  摧毁附近物体（id 见【附近物体】）\n'
    '{"op":"create_npc","x":..,"y":..,"name":"人名","race":"民族","role":"身份",'
    '"personality":"性格","appearance":"外貌"}\n'
    '{"op":"move_player","dx":..,"dy":..}  或绝对 x/y；必须可通行\n'
    '{"op":"damage_player","amount":1-50}{"op":"heal_player","amount":1-50}\n'
    '{"op":"damage_npc","npc":"名字","amount":1-50}{"op":"heal_npc","npc":"名字","amount":1-50}\n'
    '{"op":"grant","item":"物品名","qty":1-20}  放入玩家背包\n'
    '{"op":"set_npc","name":"名字","hostile":0或1,"mood":"情绪","status":"处境",'
    '"anger":0-100,"morale":0-100,"hp":整数,"relation_value":-5到5,"relation_kind":"死敌|相识|盟友",'
    '"note":"原因"}  改变某人的态度/伤势（用于安抚、威吓、治疗）\n'
    '{"op":"set_weather","text":"天气"}\n'
    '{"op":"event","kind":"discovery|conflict|magic|economy|weather","text":"发生了什么"}\n'
    '{"op":"memory","npc":"名字","kind":"fact|promise|grudge|debt|goal","about":"人或地","text":"记住的事"}\n'
    '{"op":"relation","a_kind":"npc|nation","a_name":"..","b_kind":"npc|nation","b_name":"..",'
    '"kind":"盟友|敌对|债主|亲属|师徒","value":-5到5,"note":"原因"}\n'
    "以下效果会改变**游戏程序本身**（世界级能力，慎用，必须有剧情依据）：\n"
    '{"op":"rule","key":"规则名","value":值,"reason":"为什么世界规则变了"}\n'
    '{"op":"hook","hook":"钩子名","expr":"lambda ctx: ...","reason":"..."}\n'
    '{"op":"code","source":"python 代码","reason":"..."}  用沙箱代码修改游戏行为\n'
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
        f"2) 可行时，用提供的工具并行表达结果（改地形/生成或摧毁物体/生成人物/移动/物品/事件/规则或代码补丁等），"
        f"并给出第二人称叙事正文（40-100字）；用 set_cost_hours 声明本次动作耗时（>=0，<={max_hours}）。"
        "不要只写空话不做效果。\n"
        "3) 若这是一个值得反复使用的通用动作，用 register_action 登记（同时给出本次效果工具）。\n"
        "4) 若玩家表达的是改变世界规则的意愿，才使用 apply_rule 或 apply_code，并给出理由；"
        "沙箱代码的限制见 apply_code 工具说明。\n"
        "5) 所有自然语言字段（name/title/desc/detail/text/status/note/reason 等）"
        "和叙事正文只能使用简体中文，不得夹带任何英文单词、英文标识符或英文状态名；"
        "register_action.name 是唯一例外，可用英文或拼音短名。\n"
        "6) 叙事正文只写玩家能直接看到、听到或感受到的故事画面与结果，"
        "不要输出分析过程、可行性判断、规则说明、注释、Markdown 标记（如 **、#、```）、"
        "清单或向系统/玩家征求确认的元话语；不可行时直接用一句符合世界口吻的话说明失败原因。"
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
        if key == "action" or value in (None, "", [], {}):
            continue
        label = _FACT_FIELD_ZH.get(key, key)
        if key == "cause":
            value = _CAUSE_ZH.get(str(value), str(value))
        elif key == "terrain":
            value = TERRAIN.get(str(value), ("", "", "野外"))[2]
        elif key == "actor":
            value = str(value)
        parts.append(f"{label}={value}")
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
    '{"title":"任务名(4-10字)","summary":"任务背景(40-80字)","objective":"玩家要做什么(20-40字)",'
    '"stakes":"失败后果(15-30字)","hint":"去哪找线索(15-30字)",'
    '"refs":[{"kind":"npc|nation|object|place|zone|chunk","name":"..."}],'
    '"ensure_entity":[{"name":"新人物名","race":"民族","role":"身份","personality":"性格","appearance":"外貌","dx":0,"dy":1}]}'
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
