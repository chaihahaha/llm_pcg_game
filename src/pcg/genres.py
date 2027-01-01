"""World genre presets, naming rules and code-side style validation (F-50..F-53).

The model is good at inventing coherent lore but, left unconstrained, it
slides into jargon soup: five nations built from the same coined roots and a
uniform "decaying crystal world" tone.  A genre preset gives it a familiar
cultural ground, explicit tech/magic ceilings and forbidden jargon roots, while
the validator below enforces the glossary budget and retries once with reasons.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .rng import hash_int
from .tokens import english_words, strip_english

MAX_GLOSSARY = 5
MAX_MEANING_CHARS = 12
MAX_PREMISE_CHARS = 40
EXPECTED_TOUCHSTONES = 3
GLOSSARY_ADD_LIMIT = 1

# Common administrative / nationality suffixes that do not count as a "root"
# when checking whether two nation names reuse the same morpheme.
_NATION_STOP_CHARS = set("国王帝邦联盟城朝代公伯侯领主府镇村港社会团军所司局派族人")
_QUOTE_CHARS = "「」『』《》\"'“”‘’"


GENRE_PRESETS: Dict[str, Dict[str, Any]] = {
    "frontier": {
        "key": "frontier",
        "label": "中古边镇（低魔）",
        "summary": "低魔中世纪边镇：领主、教会、商路、收成与盐税构成日常，超自然稀少而可畏。",
        "tech_cap": "铁器、马车、水磨与城墙；没有火药武器、蒸汽机、电力或现代工业。",
        "magic_cap": "低魔：只有零散神迹、草药偏方、地方迷信与罕见的古代遗物，魔法不能普及，也不能替代劳作。",
        "anchors": ["秋收", "驿道", "盐税", "领主城堡", "乡村教堂", "集市"],
        "forbidden_roots": ["晶", "烬", "裂", "痕", "颅", "曜", "蚀", "熵", "冥", "墟",
                            "穹", "煞", "骸", "溟", "裂辉", "晶化", "星核", "灵脉",
                            "以太", "力场", "矩阵"],
        "tone": "克制、接地气的现实主义奇幻；危险来自人性、生计与权力，而不是术语轰炸。",
        "fallback_premise": "边镇连年歉收，盐价飞涨，领主与教会互相推诿。",
        "fallback_glossary": {"老石龛": "乡里供奉的无名石龛"},
    },
    "folklore": {
        "key": "folklore",
        "label": "乡土志怪",
        "summary": "山村与宗族社会：祠堂、庙会、乡约、婚丧嫁娶；怪异藏在日常禁忌与口耳相传里。",
        "tech_cap": "农耕手作时代：铁农具、纺车、木船与油灯；没有蒸汽、电力与火器普及。",
        "magic_cap": "低玄志怪：禁忌、托梦、风水与精怪传闻，灵验有代价且不能公开滥用。",
        "anchors": ["庙会", "宗祠", "秋祭", "乡约", "婚丧", "赶集"],
        "forbidden_roots": ["晶", "烬", "裂", "痕", "颅", "曜", "蚀", "熵", "冥", "墟",
                            "穹", "煞", "骸", "溟", "星核", "灵脉", "以太", "力场",
                            "矩阵", "机甲"],
        "tone": "带着烟火气与乡土禁忌的志怪故事；先有村邻宗族的人情利害，再有怪异。",
        "fallback_premise": "村里古井夜夜作响，宗族与庙祝各执一词。",
        "fallback_glossary": {"井娘娘": "古井里传闻显灵的乡土神"},
    },
    "age_of_sail": {
        "key": "age_of_sail",
        "label": "大航海港湾",
        "summary": "帆船时代的港口、商帮、船税与海盗：航线、信风、补给和契约决定命运。",
        "tech_cap": "风帆木船、罗盘、火绳枪与港口工场；没有蒸汽铁甲舰与电力。",
        "magic_cap": "低魔：海神禁忌、护身符与老水手的怪谈，少有可验证的法术。",
        "anchors": ["港口", "船税", "商帮", "灯塔", "码头工会", "远洋航线"],
        "forbidden_roots": ["晶", "烬", "裂", "痕", "颅", "曜", "蚀", "熵", "冥", "墟",
                            "穹", "煞", "骸", "溟", "星核", "灵脉", "以太", "力场",
                            "矩阵", "精灵"],
        "tone": "潮湿、喧闹、充满机会与债务的港口冒险；冲突来自税收、航线与契约。",
        "fallback_premise": "新总督加征船税，渔民与走私客暗中结盟。",
        "fallback_glossary": {"海神契": "渔民出海前立下的禁忌契约"},
    },
    "industrial": {
        "key": "industrial",
        "label": "煤铁工业",
        "summary": "煤铁、铁路、工厂与工会并存的工业城镇：蒸汽、账单、罢工与事故。",
        "tech_cap": "蒸汽机、铁路、电报与煤铁工厂；没有电力普及、计算机与核能。",
        "magic_cap": "几乎无魔法：只有矿工传说、迷信与旧日怪谈，现实利害压倒超自然。",
        "anchors": ["铁路", "工会", "矿镇", "集市", "教堂", "典当行"],
        "forbidden_roots": ["晶", "烬", "裂", "痕", "颅", "曜", "蚀", "熵", "冥", "墟",
                            "穹", "煞", "骸", "溟", "星核", "灵脉", "以太", "力场",
                            "矩阵", "魔法"],
        "tone": "冷峻写实的工业年代剧；冲突来自工钱、工时、矿难与阶层。",
        "fallback_premise": "铁路修到矿镇，矿主压低工钱，工人酝酿罢工。",
        "fallback_glossary": {"炉神": "矿工下井前祭拜的炉火之神"},
    },
    "eastern": {
        "key": "eastern",
        "label": "东方江湖（低玄）",
        "summary": "古代州县与江湖门派：镖局、县衙、茶马古道、武学与稀薄内功。",
        "tech_cap": "冷兵器与手工业：铁器、马车、楼船、驿传；没有火器普及与蒸汽工业。",
        "magic_cap": "低玄：内息、轻功与师门绝学，强者仍是血肉之躯，不能飞天遁地或呼风唤雨。",
        "anchors": ["镖局", "县衙", "茶马古道", "庙会", "族学", "江湖帖"],
        "forbidden_roots": ["晶", "烬", "裂", "痕", "颅", "曜", "蚀", "熵", "冥", "墟",
                            "穹", "煞", "骸", "溟", "星核", "灵脉", "以太", "力场",
                            "矩阵", "蒸汽"],
        "tone": "有烟火气的江湖公案与市井人情；恩怨和规矩比神功更重要。",
        "fallback_premise": "驿道连出命案，镖局与县衙互相推诿，江湖传言四起。",
        "fallback_glossary": {"内息": "武人调息运气的基础法门"},
    },
    "post_ruin": {
        "key": "post_ruin",
        "label": "接地气废土",
        "summary": "旧文明崩塌后的聚居点：水、电、零件、配给与拾荒，科技残片可修但难懂。",
        "tech_cap": "旧时代机械与简单电路可修补使用，不能大规模制造；没有太空科技与超级武器。",
        "magic_cap": "基本无魔法：只有对旧机器的敬畏与怪谈。",
        "anchors": ["集市", "水塔", "配给站", "拾荒", "铁轨", "旧货摊"],
        "forbidden_roots": ["晶化", "晶核", "裂辉", "熵", "以太", "力场", "矩阵", "星核", "灵脉"],
        "tone": "务实、带黑色幽默的废土日常；冲突围绕水、电、零件与配给。",
        "fallback_premise": "净水配额被巡逻队克扣，拾荒者密谋夺回水塔。",
        "fallback_glossary": {"锈神": "拾荒者敬畏的旧机器之魂"},
    },
}

GENRE_KEYS = list(GENRE_PRESETS.keys())
AUTO_GENRES = ["frontier", "folklore", "age_of_sail", "industrial", "eastern"]


def get_genre(key: str) -> Optional[Dict[str, Any]]:
    return GENRE_PRESETS.get(str(key or "").strip().lower())


def resolve_genre(value: Any, seed: int = 0, logger=None) -> Tuple[str, Dict[str, Any]]:
    """Resolve config/CLI genre: explicit key, ``auto``, or default frontier."""
    raw = str(value or "").strip().lower()
    if raw in ("", "default", "none"):
        raw = "frontier"
    if raw == "auto":
        idx = hash_int(int(seed or 0), "world_genre", mod=len(AUTO_GENRES))
        raw = AUTO_GENRES[idx]
    preset = GENRE_PRESETS.get(raw)
    if preset is None:
        if logger:
            logger.warning("未知题材 %r，回退到 frontier（可选：%s, auto）",
                           value, ", ".join(GENRE_KEYS))
        raw, preset = "frontier", GENRE_PRESETS["frontier"]
    return raw, preset


def _clean(text: Any, limit: int = 80) -> str:
    return str(text or "").strip().strip(_QUOTE_CHARS)[:limit]


def looks_like_terrain_labels(raw: Any) -> bool:
    """Old saves stored terrain symbol labels under ``data.glossary``.

    New worlds use ``data.terrain_labels`` for that and reserve ``data.glossary``
    for lore terms (multi-character proper nouns).
    """
    if not isinstance(raw, dict) or not raw:
        return False
    return all(len(str(k).strip()) <= 1 for k in raw)


def normalize_glossary(raw: Any) -> Dict[str, str]:
    """Accept a dict or a list of {term, meaning} / [term, meaning] pairs."""
    out: Dict[str, str] = {}
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = []
        for item in raw:
            if isinstance(item, dict):
                term = (item.get("term") or item.get("name") or item.get("word")
                        or item.get("专名") or item.get("词"))
                meaning = (item.get("meaning") or item.get("desc") or item.get("explanation")
                           or item.get("解释") or item.get("释义") or "")
                items.append((term, meaning))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                items.append((item[0], item[1]))
            elif isinstance(item, str) and item.strip():
                text = item.strip()
                for sep in ("：", ":", "——", "—", " - "):
                    if sep in text:
                        term, meaning = text.split(sep, 1)
                        items.append((term, meaning))
                        break
                else:
                    items.append((text, ""))
    else:
        items = []
    for term, meaning in items:
        t = _clean(term, 24)
        m = _clean(meaning, 60)
        if t:
            out[t] = m
    return out


def normalize_touchstones(raw: Any) -> List[str]:
    if isinstance(raw, str):
        for sep in ("、", "，", ",", "；", ";", "|"):
            raw = raw.replace(sep, "\n")
        parts = raw.splitlines()
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        parts = []
    out: List[str] = []
    for item in parts:
        s = _clean(item, 20)
        if s and s not in out:
            out.append(s)
    return out


def _style_fields(data: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Text fields where coined jargon roots are forbidden by the preset."""
    fields: List[Tuple[str, str]] = [
        ("世界名", str(data.get("name") or "")),
        ("前提", str(data.get("premise") or "")),
        ("核心矛盾", str(data.get("tension") or "")),
        ("玩家来历", str(data.get("player_hook") or "")),
    ]
    for i, t in enumerate(normalize_touchstones(data.get("touchstones"))):
        fields.append((f"文化锚点{i + 1}", t))
    for term, meaning in normalize_glossary(data.get("glossary")).items():
        fields.append(("专名", term))
        fields.append(("专名释义", meaning))
    for n in data.get("nations") or []:
        if isinstance(n, dict):
            fields.append(("国名", str(n.get("name") or "")))
            fields.append(("族名", str(n.get("race") or "")))
    return fields


def banned_root_hits(data: Dict[str, Any], preset: Dict[str, Any]) -> List[str]:
    roots = [str(r) for r in preset.get("forbidden_roots") or [] if str(r)]
    hits: List[str] = []
    seen = set()
    for label, text in _style_fields(data):
        for root in roots:
            if root and root in text and (label, text, root) not in seen:
                seen.add((label, text, root))
                hits.append(f"{label}「{text[:24]}」使用了禁用词根「{root}」")
    return hits


def duplicate_nation_roots(data: Dict[str, Any]) -> List[str]:
    """Same non-suffix character reused across >=2 distinct nation names."""
    names: List[str] = []
    for n in data.get("nations") or []:
        if isinstance(n, dict) and str(n.get("name") or "").strip():
            names.append(str(n["name"]).strip())
    if len(names) < 2:
        return []
    owners: Dict[str, set] = {}
    for name in names:
        for ch in set(name):
            if ch in _NATION_STOP_CHARS or not ("\u4e00" <= ch <= "\u9fff"):
                continue
            owners.setdefault(ch, set()).add(name)
    reasons: List[str] = []
    for ch, ns in owners.items():
        if len(ns) >= 2:
            reasons.append(f"国名重复使用字根「{ch}」（{'、'.join(sorted(ns))}）")
    return reasons


_PLAYER_REF_WORDS = ("你", "您", "玩家", "旅人")
_HANDOVER_RECIPIENT_VERBS = (
    "交给", "递给", "送给", "塞给", "赠给", "转交", "交付", "给予",
    "递到", "交到", "塞到", "放进", "放入", "塞进", "揣进", "收进", "塞入",
)
_HANDOVER_BARE_RE = re.compile(
    r"(?:递|塞)(?:了)?(?:过来|来)|(?:递|塞)到(?:跟前|面前|手边|手里)|拿着[，,、]"
)
# "给你指条路 / 给你说个事" are speech, not a physical hand-over.
_GIVE_REF_EXCLUDE = (
    "指", "说", "讲", "看", "带", "领", "介", "提", "出", "打", "支", "留",
    "腾", "帮", "做", "当", "报", "通", "念", "读", "听", "闻", "瞧", "瞅",
    "想", "算", "聊", "谈", "问", "答", "回", "应", "解", "推", "警", "保",
    "承", "许", "时间", "机会", "主意", "建议", "路", "话", "消息", "线索",
    "提示", "法子", "办法", "教训", "颜色看", "明白", "信", "方便", "交代",
    "说法", "忠告",
)


def _player_ref_pattern(player_name: str = "") -> str:
    names = list(_PLAYER_REF_WORDS)
    if player_name and player_name not in names:
        names.append(player_name)
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


def claims_player_handover(text: Any, player_name: str = "",
                           *, bare: bool = True) -> bool:
    """True when prose claims an NPC physically handed an item to the player.

    Dialogue has no effect layer: an NPC can only speak.  A reply like
    "摸出一把干草茎递过来" (or a ``remember`` note saying "给旅人一小把干草茎")
    writes a phantom gift into prose and memory while the inventory never
    changes.  The caller rejects/retries or strips such claims.
    """
    raw = str(text or "")
    if not raw:
        return False
    refs = _player_ref_pattern(player_name)
    verbs = "|".join(re.escape(v) for v in _HANDOVER_RECIPIENT_VERBS)
    if re.search(rf"(?:{verbs})\s*(?:了|给)?\s*(?:{refs})", raw):
        return True
    excludes = "|".join(re.escape(w) for w in _GIVE_REF_EXCLUDE)
    if re.search(rf"给(?:了|与|予)?\s*(?:{refs})(?!\s*(?:{excludes}))", raw):
        return True
    if bare and _HANDOVER_BARE_RE.search(raw):
        return True
    return False


def strip_handover_claims(text: Any, player_name: str = "",
                          fallback: str = "") -> str:
    """Drop sentences that claim a physical hand-over to the player."""
    raw = str(text or "")
    if not raw or not claims_player_handover(raw, player_name):
        return raw
    parts = re.split(r"(?<=[。！？!?\n])", raw)
    kept = [p for p in parts if p and not claims_player_handover(p, player_name)]
    cleaned = "".join(kept).strip()
    return cleaned or fallback


def clean_world_text(value: Any, fallback: str = "") -> str:
    """Strip leaked English words from persisted prose, falling back if empty."""
    raw = str(value or "").strip()
    if not raw:
        return fallback
    if not english_words(raw):
        return raw
    cleaned = strip_english(raw)
    return cleaned if cleaned and not english_words(cleaned) else fallback


def world_english_leaks(data: Dict[str, Any]) -> List[str]:
    """Natural-language fields in a world JSON object that contain English."""
    reasons: List[str] = []

    def chk(label: str, val: Any) -> None:
        if not isinstance(val, str):
            return
        hits = english_words(val)
        if hits:
            reasons.append(
                f"{label} 夹带英文「{hits[0]}」；所有自然语言文本只能使用简体中文")

    for key in ("name", "era", "premise", "tension", "player_hook", "cosmology",
                "magic_system", "tech_baseline", "summary"):
        chk(key, data.get(key))
    gl = data.get("glossary")
    if isinstance(gl, dict):
        for term, meaning in gl.items():
            chk("glossary.term", term)
            chk("glossary.meaning", meaning)
    touch = data.get("touchstones")
    if isinstance(touch, list):
        for i, item in enumerate(touch):
            chk(f"touchstones[{i}]", item)
    nations = data.get("nations")
    if isinstance(nations, list):
        for i, nation in enumerate(nations):
            if not isinstance(nation, dict):
                continue
            for key in ("name", "race", "gov", "tech", "magic", "summary"):
                chk(f"nations[{i}].{key}", nation.get(key))
            resources = nation.get("resources")
            if isinstance(resources, list):
                for j, res in enumerate(resources):
                    chk(f"nations[{i}].resources[{j}]", res)
    rels = data.get("relations")
    if isinstance(rels, list):
        for i, rel in enumerate(rels):
            if not isinstance(rel, dict):
                continue
            for key in ("a", "b", "kind", "note"):
                chk(f"relations[{i}].{key}", rel.get(key))
    return reasons


def validate_world_style(data: Dict[str, Any], preset: Dict[str, Any]) -> List[str]:
    """Return human-readable violations (empty list == acceptable)."""
    if not isinstance(data, dict) or not data:
        return ["世界输出为空或不是 JSON 对象"]
    reasons: List[str] = []
    premise = str(data.get("premise") or "").strip()
    if not premise:
        reasons.append("缺少 premise（一句话通俗前提）")
    elif len(premise) > MAX_PREMISE_CHARS:
        reasons.append(f"premise 超过 {MAX_PREMISE_CHARS} 字（{len(premise)} 字）")

    glossary = normalize_glossary(data.get("glossary"))
    if not glossary:
        reasons.append("缺少 glossary（1-5 个非日常专名及 ≤12 字解释）")
    elif len(glossary) > MAX_GLOSSARY:
        reasons.append(f"glossary 超过 {MAX_GLOSSARY} 个（共 {len(glossary)} 个）")
    for term, meaning in glossary.items():
        if not meaning:
            reasons.append(f"专名「{term}」缺少解释")
        elif len(meaning) > MAX_MEANING_CHARS:
            reasons.append(f"专名「{term}」的解释超过 {MAX_MEANING_CHARS} 字（{len(meaning)} 字）")

    touch = normalize_touchstones(data.get("touchstones"))
    if len(touch) < EXPECTED_TOUCHSTONES:
        reasons.append(f"touchstones 需要 {EXPECTED_TOUCHSTONES} 个熟悉文化锚点（当前 {len(touch)} 个）")
    if not str(data.get("tension") or "").strip():
        reasons.append("缺少 tension（当前核心矛盾 1 句）")
    if not str(data.get("player_hook") or "").strip():
        reasons.append("缺少 player_hook（玩家为何在此）")

    reasons.extend(banned_root_hits(data, preset))
    reasons.extend(duplicate_nation_roots(data))
    reasons.extend(world_english_leaks(data))
    return reasons


def sanitize_world_style(data: Dict[str, Any], preset: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize/bound style fields even if the retry still violated a rule."""
    data = data if isinstance(data, dict) else {}
    roots = [str(r) for r in preset.get("forbidden_roots") or [] if str(r)]

    def has_root(text: str) -> bool:
        return any(r in text for r in roots)

    premise = clean_world_text(data.get("premise"))
    if not premise or len(premise) > MAX_PREMISE_CHARS or has_root(premise):
        premise = str(preset.get("fallback_premise") or "").strip()[:MAX_PREMISE_CHARS]
    glossary: Dict[str, str] = {}
    for raw_term, raw_meaning in normalize_glossary(data.get("glossary")).items():
        term = clean_world_text(raw_term)
        meaning = clean_world_text(raw_meaning)
        if not term or not meaning:
            continue
        if has_root(term) or has_root(meaning):
            continue
        # preserve the term even if the explanation overshoots the budget:
        # truncation is better than dropping the core concept entirely
        glossary[term[:16]] = meaning[:MAX_MEANING_CHARS]
        if len(glossary) >= MAX_GLOSSARY:
            break
    if not glossary:
        glossary = dict(preset.get("fallback_glossary") or {})
    touch = []
    for item in normalize_touchstones(data.get("touchstones")):
        cleaned = clean_world_text(item)
        if cleaned and not has_root(cleaned):
            touch.append(cleaned)
    for anchor in preset.get("anchors") or []:
        if len(touch) >= EXPECTED_TOUCHSTONES:
            break
        if anchor not in touch:
            touch.append(anchor)
    touch = touch[:EXPECTED_TOUCHSTONES]
    tension = clean_world_text(data.get("tension"))
    if not tension or has_root(tension):
        tension = "各方为生计与权力争执不下，普通人被夹在中间。"
    if len(tension) > 120:
        tension = tension[:120]
    player_hook = clean_world_text(data.get("player_hook"))
    if not player_hook or has_root(player_hook):
        player_hook = "你因一桩旧债来到此地，必须想办法活下去。"
    if len(player_hook) > 120:
        player_hook = player_hook[:120]
    return {
        "premise": premise,
        "glossary": glossary,
        "touchstones": touch,
        "tension": tension,
        "player_hook": player_hook,
    }
