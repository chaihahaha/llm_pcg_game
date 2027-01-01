"""Native tool-calling schema registry and dispatcher (F-41).

The schema is generated from the same authoritative tables the engine uses
(``terrain.TERRAIN``, ``terrain.KIND_ALIASES``, ``rules.DEFAULTS``,
``rules.HOOKS``), so a new terrain/rule/hook automatically shows up in the
model's toolbox instead of drifting away from a handwritten prompt.

Every handler funnels into the exact same validation/application path as the
legacy JSON protocol (``effects.apply_program``, ``EvolutionEngine._apply``,
``Rules.set_rule`` / ``add_code_patch``), and every accepted/rejected call is
recorded in ``ToolBox.audit`` for tests and harness observability.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from . import prompts
from .effects import MAX_REACH, time_skip_claim
from .genres import (GLOSSARY_ADD_LIMIT, MAX_GLOSSARY, MAX_MEANING_CHARS,
                     claims_player_handover, get_genre,
                     looks_like_terrain_labels, normalize_glossary)
from .rules import (DEFAULTS, HOOKS, SIM_RULE_OPS, SIM_TRIGGERS, resolve_rule_key)
from .sandbox import validate_code
from .sim import MOOD_LABELS
from .terrain import KIND_ALIASES, TERRAIN, is_solid, normalize
from .tokens import english_words


def _iter_tool_calls(response: Any) -> List[dict]:
    """Return only well-formed tool-call dicts from an arbitrary response."""
    if not isinstance(response, dict):
        return []
    raw = response.get("tool_calls")
    if not isinstance(raw, list):
        return []
    return [c for c in raw if isinstance(c, dict)]


def _response_content(response: Any) -> str:
    if not isinstance(response, dict):
        return ""
    return str(response.get("content") or "").strip()


TERRAIN_ENUM = sorted(TERRAIN.keys())
KIND_ENUM = sorted(set(KIND_ALIASES.keys()) | {"object"})
RULE_ENUM = sorted(DEFAULTS.keys())
MOOD_ENUM = list(MOOD_LABELS.values())
EVENT_KINDS = ["politics", "economy", "magic", "weather", "wildlife",
               "conflict", "discovery", "event"]
MISC_OPS = ["event", "grant", "set_weather", "damage_player", "heal_player",
            "damage_npc", "heal_npc", "memory", "relation", "complete_quest"]
REACTION_ACTIONS = ["none", "trade", "attack", "info", "quest"]
RELATION_KINDS = ["盟友", "敌对", "债主", "亲属", "师徒", "相识", "中立", "世仇", "贸易"]

# Wording that says a tile is meant to be walked through.  Models kept using
# terrain="cave" for a tunnelled gap / mine-mouth because "洞穴" sounds
# enterable, but cave is a solid rock terrain in TERRAIN and blocked movement
# right after the narrative said the gap was open.  Passable ground types
# (road/ruins/hill/grass...) must be used for openings.
_PASSAGE_WORDS: Tuple[str, ...] = (
    "豁口", "缝隙", "通道", "通路", "入口", "坑道", "隧道",
    "猫腰", "容一人", "可通行", "穿过", "通过", "门洞", "路口", "小径",
)
# Wording used when an update_object claims an obstacle was cleared away.
# On a solid terrain tile that claim is false unless the same program also
# turns that exact tile into passable terrain with set_tile.
_CLEAR_PASSAGE_WORDS: Tuple[str, ...] = (
    "豁口", "缝隙", "通道", "通路", "入口", "坑道", "隧道", "门洞", "路口",
    "小径", "窄道", "窄口", "猫腰", "容一人", "可通行", "能通行", "穿过", "通过",
    "清出", "清开", "清理出", "打通", "撬开", "搬开", "推开", "移开", "拆开",
)

# Natural-language fields of action tools; technical fields (terrain, kind, op,
# rule key, sandbox source, register_action.name) may stay ASCII.
_ACTION_TEXT_FIELDS: Dict[str, Tuple[str, ...]] = {
    "set_tile": ("name", "desc", "detail"),
    "create_object": ("name", "desc"),
    "destroy_object": ("desc",),
    "update_object": ("desc",),
    "create_npc": ("name", "race", "role", "personality", "appearance"),
    "set_npc": ("name", "mood", "status", "note"),
    "world_misc": ("text", "item", "name", "about", "note", "reason"),
    "apply_rule": ("reason",),
    "apply_code": ("reason",),
    "define_rule": ("description", "reason"),
    "remove_rule": ("reason",),
    "register_action": ("title", "description"),
}


def _first_english_leak(fields: Tuple[str, ...], args: Dict[str, Any]) -> Tuple[str, str]:
    for field in fields:
        val = args.get(field)
        if not isinstance(val, str):
            continue
        hits = english_words(val)
        if hits:
            return field, hits[0]
    return "", ""


def _english_error(tool: str, field: str, word: str) -> str:
    return (f"{tool}.{field} 夹带英文「{word}」；所有自然语言字段"
            "只能使用简体中文，请改写后重新调用")


def _changes_english_leak(raw: Any) -> Tuple[str, str]:
    if not isinstance(raw, list):
        return "", ""
    for i, ch in enumerate(raw):
        if not isinstance(ch, dict):
            continue
        field, word = _first_english_leak(
            ("name", "desc", "race", "role", "personality", "detail",
             "status", "note", "text", "about", "reason"), ch)
        if field:
            return f"changes[{i}].{field}", word
        sub = ch.get("set")
        if isinstance(sub, dict):
            field, word = _first_english_leak(
                ("gov", "tech", "magic", "summary"), sub)
            if field:
                return f"changes[{i}].set.{field}", word
    return "", ""


def _normalize_evolve_args(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Recover shorthand bare-array arguments emitted by local models.

    Some llama.cpp chat templates emit tool arguments as the array value
    itself (for example ``report_evolution`` with a bare list of events, or
    ``apply_changes`` with a bare list of changes).  ``llm._parse_tool_calls``
    keeps the non-object payload under ``{"value": ...}``; map it onto the
    field declared by the schema so valid reports/events are not rejected as
    empty and the two-phase follow-up can still ask for concrete changes.
    """
    if not isinstance(args, dict) or set(args.keys()) != {"value"}:
        return args
    val = args.get("value")
    if name == "apply_changes" and isinstance(val, list):
        return {"changes": val}
    if name != "report_evolution":
        return args
    if isinstance(val, str) and val.strip():
        return {"events": [{"kind": "event", "text": val.strip()}]}
    if not isinstance(val, list) or not val:
        return args
    if all(isinstance(x, dict) and str(x.get("type") or "").strip() for x in val):
        return {"changes": val}
    events: List[dict] = []
    for item in val:
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if not text:
                text = str(item.get("summary") or item.get("note")
                           or item.get("desc") or "").strip()
            if not text:
                continue
            kind = str(item.get("kind") or "event").strip()
            if kind not in EVENT_KINDS:
                kind = "event"
            events.append({"kind": kind, "text": text})
        elif str(item).strip():
            events.append({"kind": "event", "text": str(item).strip()})
    return {"events": events} if events else args


def _evolve_english_leak(name: str, args: Dict[str, Any]) -> Tuple[str, str]:
    if name == "report_evolution":
        field, word = _first_english_leak(("summary", "history", "weather", "era"), args)
        if field:
            return field, word
        events = args.get("events")
        if isinstance(events, list):
            for i, ev in enumerate(events):
                if not isinstance(ev, dict):
                    continue
                field, word = _first_english_leak(("text",), ev)
                if field:
                    return f"events[{i}].{field}", word
        field, word = _changes_english_leak(args.get("changes"))
        if field:
            return field, word
    elif name == "glossary_add":
        field, word = _first_english_leak(("term", "meaning"), args)
        if field:
            return field, word
    elif name == "apply_changes":
        return _changes_english_leak(args.get("changes"))
    return "", ""


def _dialogue_english_leak(name: str, args: Dict[str, Any]) -> Tuple[str, str]:
    fields = {
        "remember": ("text", "about"),
        "update_relation": ("note",),
        "update_quest": ("title", "summary"),
    }.get(name)
    if fields:
        return _first_english_leak(fields, args)
    return "", ""


def _story_english_leak(args: Dict[str, Any]) -> Tuple[str, str]:
    field, word = _first_english_leak(
        ("title", "summary", "objective", "stakes", "hint"), args)
    if field:
        return field, word
    entities = args.get("ensure_entity")
    if isinstance(entities, list):
        for i, ent in enumerate(entities):
            if not isinstance(ent, dict):
                continue
            field, word = _first_english_leak(
                ("name", "race", "role", "personality", "appearance", "desc"), ent)
            if field:
                return f"ensure_entity[{i}].{field}", word
    return "", ""


def _fn(name: str, description: str, properties: Dict[str, Any],
        required: Optional[List[str]] = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required or []),
            },
        },
    }


def _xy_props() -> Dict[str, Any]:
    return {
        "x": {"type": "integer", "description": f"世界坐标 x（向东增大，距玩家≤{MAX_REACH}）"},
        "y": {"type": "integer", "description": f"世界坐标 y（向南增大，距玩家≤{MAX_REACH}）"},
        "dx": {"type": "integer", "description": f"相对玩家横向偏移 -{MAX_REACH}..{MAX_REACH}（正东为正，与 x/y 二选一）"},
        "dy": {"type": "integer", "description": f"相对玩家纵向偏移 -{MAX_REACH}..{MAX_REACH}（正南为正，与 x/y 二选一）"},
    }


_TOOL_DEFS: Dict[str, dict] = {}


def _reg(name: str, description: str, properties: Dict[str, Any],
         required: Optional[List[str]] = None) -> None:
    _TOOL_DEFS[name] = _fn(name, description, properties, required)


_reg("set_tile", "把玩家附近一格的地形改成指定类型（挖地/烧荒/铺路等）。",
     {**_xy_props(),
      "terrain": {"type": "string", "enum": TERRAIN_ENUM},
      "name": {"type": "string", "description": "这一格的短名"},
      "desc": {"type": "string", "description": "新的具体描述"},
      "detail": {"type": "string", "description": "细看时的细节描述"}},
     ["terrain"])

_reg("create_object", "在玩家附近生成一个物体（竖井口、落石、掉落物、路标等）。",
     {**_xy_props(),
      "kind": {"type": "string", "enum": KIND_ENUM},
      "name": {"type": "string"},
      "desc": {"type": "string"},
      "solid": {"type": "boolean", "description": "是否阻挡通行"}},
     ["kind", "name"])

_reg("destroy_object", f"摧毁玩家 {MAX_REACH} 格内的一个物体（id 见附近物体列表）。",
     {"id": {"type": "integer"}, "desc": {"type": "string", "description": "被毁后的样子"}},
     ["id"])

_reg("update_object", f"更新玩家 {MAX_REACH} 格内既有物体的外观或现状（如拨开积雪露出刻痕、打开暗格、把石头推正、熄灭火焰等）。"
     "若该物体所在格地形是 mountain/cave 等实心地形，单靠本工具（含 solid:false）不能让路通行；"
     "要清开通道必须同时对同一坐标调用 set_tile 改成 road/ruins/hill/grass 等可通行地形。",
     {"id": {"type": "integer", "description": "既有物体的 #id（见附近物体列表）"},
      "desc": {"type": "string", "description": "变化后的具体现状描述（与 solid 至少填一项）"},
      "solid": {"type": "boolean",
                "description": "可选：是否阻挡通行（仅当地形本身可通行时设为 false 才能清出通路；实心地形请同时 set_tile）"}},
     ["id"])

_reg("move_object", f"把玩家 {MAX_REACH} 格内的一个既有物体或生物移到附近另一格（牵羊、搬箱、推车等）。",
     {"id": {"type": "integer", "description": "既有物体的 #id（见附近物体列表）"},
      "x": {"type": "integer", "description": f"目标世界坐标 x（距玩家≤{MAX_REACH}，可省略改用 dx）"},
      "y": {"type": "integer", "description": f"目标世界坐标 y（距玩家≤{MAX_REACH}，可省略改用 dy）"},
      "dx": {"type": "integer", "description": f"目标格相对玩家位置的横向偏移 -{MAX_REACH}..{MAX_REACH}"},
      "dy": {"type": "integer", "description": f"目标格相对玩家位置的纵向偏移 -{MAX_REACH}..{MAX_REACH}"}},
     ["id"])

_reg("create_npc", "在玩家附近生成一位新人物。",
     {**_xy_props(),
      "name": {"type": "string"},
      "race": {"type": "string"},
      "role": {"type": "string"},
      "personality": {"type": "string"},
      "appearance": {"type": "string"}},
     ["name"])

_reg("move_player", "把玩家移动到附近一格（必须可通行）。",
     _xy_props(), [])

_reg("set_npc", "改变某位人物的态度、情绪、处境、伤势或与玩家的关系。",
     {"name": {"type": "string"},
      "hostile": {"type": "boolean"},
      "mood": {"type": "string", "enum": MOOD_ENUM},
      "status": {"type": "string",
                 "description": "人物当前的简短处境（不超过24字）；处境变化时必须填"},
      "anger": {"type": "number"},
      "morale": {"type": "number"},
      "hunger": {"type": "number"},
      "fatigue": {"type": "number"},
      "hp": {"type": "integer"},
      "relation_value": {"type": "number"},
      "relation_kind": {"type": "string"},
      "note": {"type": "string",
               "description": "本次变化的原因或经过"}},
     ["name"])

_reg("world_misc", "其他世界效果：记录事件、给物品、改天气、伤害/治疗、写入记忆或关系、完成任务。",
     {"op": {"type": "string", "enum": MISC_OPS},
      "text": {"type": "string"},
      "kind": {"type": "string"},
      "item": {"type": "string"},
      "qty": {"type": "integer",
              "description": "正数只放入玩家背包；负数表示从玩家背包交出或消耗。送给 NPC 时只用负数扣减，不要加回玩家"},
      "npc": {"type": "string"},
      "name": {"type": "string"},
      "amount": {"type": "integer"},
      "about": {"type": "string"},
      "a_kind": {"type": "string", "enum": ["npc", "nation", "player"]},
      "a_name": {"type": "string"},
      "b_kind": {"type": "string", "enum": ["npc", "nation", "player"]},
      "b_name": {"type": "string"},
      "value": {"type": "integer"},
      "note": {"type": "string"},
      "reason": {"type": "string"}},
     ["op"])

_reg("apply_rule", "改写一条世界规则（世界级能力，需有剧情依据）。",
     {"key": {"type": "string", "enum": RULE_ENUM},
      "value": {"type": "string", "description": "按规则类型填数字/文本/逗号分隔的列表"},
      "reason": {"type": "string"}},
     ["key", "value"])

_reg("apply_code", "用沙箱 Python 代码改写游戏行为（世界级能力，慎用）。",
     {"source": {"type": "string", "description": "沙箱代码，可调用 api['set_rule']/api['add_hook'] 等"},
      "reason": {"type": "string"},
      "name": {"type": "string", "description": "补丁短名（可选）"}},
     ["source"])

_reg("define_rule",
     "现场编写并注册一条持续生效的事件驱动规则（沙箱仿真代码）。当玩家希望某种效果从此以后自动、反复发生"
     "（如每走一步得金币/脚下雪融化成草地/交谈后对方好感上升/每小时回血）时优先用它。"
     "规则只读 ctx，返回效果字典列表，由引擎在对应事件后自动执行并校验。"
     f"trigger 可选：{', '.join(SIM_TRIGGERS)}（{'; '.join(f'{k}={v}' for k, v in {'move': '每次成功移动后', 'tick': '时间推进后', 'talk': '每次对话结束后', 'action': '每次自由动作生效后'}.items())}）。"
     "code 必须定义 def rule(ctx): 并 return 效果列表（最多4条），可用 op："
     + "/".join(SIM_RULE_OPS) + "。沙箱不支持 import/while/class/try/.append()，列表请用 out = out + [x]。",
     {"name": {"type": "string", "description": "规则短名，中文或英文均可，≤24字"},
      "trigger": {"type": "string", "enum": list(SIM_TRIGGERS),
                  "description": "触发事件：move=每次成功移动后；tick=时间推进后；talk=每次对话结束后；action=每次自由动作生效后"},
      "description": {"type": "string", "description": "这条规则做什么（简体中文，展示给玩家与后续判断）"},
      "code": {"type": "string",
               "description": "沙箱 Python 代码，必须定义 def rule(ctx): 并返回效果字典列表，例如：\ndef rule(ctx):\n    return [{\"op\":\"grant\",\"item\":\"金币\",\"qty\":1}]"},
      "reason": {"type": "string", "description": "为什么世界规则如此（中文）"}},
     ["name", "trigger", "description", "code"])

_reg("remove_rule", "解除一条已经生效的自定义规则（按规则名）。",
     {"name": {"type": "string", "description": "要解除的规则名（见当前自定义规则摘要）"},
      "reason": {"type": "string"}},
     ["name"])

_reg("set_cost_hours", "声明本次动作耗时（小时，可向下压低程序按效果估算的耗时）。",
     {"cost_hours": {"type": "number"}},
     ["cost_hours"])

_reg("register_action", "把本次动作登记为以后可复用的动作（do <name|title>）。",
     {"name": {"type": "string", "description": "短名（英文或拼音）"},
      "title": {"type": "string", "description": "中文名"},
      "description": {"type": "string"},
      "cost_hours": {"type": "integer"}},
     ["name", "title"])

# ---- dialogue
_reg("npc_reaction", "声明 NPC 回答后的情绪与采取的行动。",
     {"mood": {"type": "string", "enum": MOOD_ENUM},
      "action": {"type": "string", "enum": REACTION_ACTIONS}},
     ["action"])

_reg("remember", "让 NPC 记住这次对话产生的新事实。只能记录谈话内容、态度或口头承诺，不得写成已把物品交给/递给玩家。",
     {"kind": {"type": "string", "enum": ["fact", "promise", "grudge", "debt", "goal"]},
      "about": {"type": "string", "description": "涉及的人或地（必须是已有实体）"},
      "text": {"type": "string", "description": "客观记录对话事实或承诺，禁止虚构已向玩家交付物品"}},
     ["text"])

_reg("update_relation", "改变 NPC 与玩家之间的关系。",
     {"kind": {"type": "string", "enum": RELATION_KINDS},
      "value": {"type": "integer", "description": "-5 到 5"},
      "note": {"type": "string"}},
     ["kind", "value"])

_reg("update_quest", "由这段对话引出一条新任务。",
     {"title": {"type": "string"}, "summary": {"type": "string"}},
     ["title"])

# ---- evolution
_CHANGE_PROPS: Dict[str, Any] = {
    "type": {"type": "string", "enum": [
        "new_object", "new_npc", "npc", "object", "tile", "relation",
        "memory", "patch", "nation"],
        "description": "改动类型。各类型必填：new_object/new_npc 需 x,y；npc 需既有NPC的 name；"
                       "object 需 id 与 desc（或 destroyed=true）；tile 需 x,y；"
                       "relation 需 a_kind,a_name,b_kind,b_name,kind,整数 value；"
                       "memory 需既有NPC的 name,text；patch 需 patch_kind；nation 需 name,set"},
    "x": {"type": "integer", "description": "世界坐标 x（new_object/new_npc/tile）"},
    "y": {"type": "integer", "description": "世界坐标 y（new_object/new_npc/tile）"},
    "kind": {"type": "string",
             "description": "new_object 的物体类型；relation 的关系类别"
                            "（盟友/敌对/贸易/债主/亲属/师徒/世仇等）；memory 的记忆类别"},
    "name": {"type": "string",
             "description": "new_object/new_npc 新名字；npc/memory 必须填既有 NPC 的名字；nation 国名"},
    "desc": {"type": "string",
             "description": "object/tile 更新后的完整现状（保留旧貌线索）；object 不能只写 note"},
    "race": {"type": "string"}, "role": {"type": "string"},
    "personality": {"type": "string"},
    "id": {"type": "integer", "description": "既有物体的 #id（object 改动必填整数）"},
    "destroyed": {"type": "boolean", "description": "object 是否被彻底摧毁"},
    "terrain": {"type": "string", "enum": TERRAIN_ENUM},
    "detail": {"type": "string", "description": "tile 的细节描述"},
    "hp_delta": {"type": "integer", "description": "npc 生命变化，正负均可"},
    "move": {"type": "array", "items": {"type": "integer"},
             "description": "npc 位移 [dx,dy]，每步最多 2 格"},
    "mood": {"type": "string", "enum": MOOD_ENUM},
    "status": {"type": "string", "description": "npc 更新后的当前处境（≤24字）"},
    "note": {"type": "string",
             "description": "npc/relation/memory 的原因或补充说明；object 最新现状请写在 desc"},
    "a_kind": {"type": "string", "enum": ["nation", "npc"]},
    "a_name": {"type": "string", "description": "关系的一方名字（必须已存在）"},
    "b_kind": {"type": "string", "enum": ["nation", "npc"]},
    "b_name": {"type": "string", "description": "关系的另一方名字（必须已存在）"},
    "value": {"type": "integer",
              "description": "relation 填 -5 到 5 的整数（绝不能填整句说明）；"
                             "patch(rule) 填规则值（整数）"},
    "text": {"type": "string", "description": "记忆内容"},
    "about": {"type": "string", "description": "记忆涉及的人或地（必须已存在）"},
    "patch_kind": {"type": "string", "enum": ["rule", "hook", "code"]},
    "key": {"type": "string", "enum": RULE_ENUM},
    "hook": {"type": "string", "enum": list(HOOKS)},
    "expr": {"type": "string"},
    "source": {"type": "string"},
    "reason": {"type": "string"},
    "set": {
        "type": "object",
        "description": "仅 nation 改动可用；relation/memory 不要填 set，"
                       "请分别写 kind/value 或 text",
        "properties": {
            "gov": {"type": "string"}, "tech": {"type": "string"},
            "magic": {"type": "string"}, "summary": {"type": "string"},
        },
    },
}

_reg("report_evolution",
     "上报本层演化后的概要、历史、天气与事件，并在 changes 数组里直接附带本步的全部实体状态改动"
     "（没有实体改动时 changes 填空数组）。不要只报名不报改动。",
     {"summary": {"type": "string"},
      "history": {"type": "string"},
      "weather": {"type": "string"},
      "era": {"type": "string"},
      "events": {
          "type": "array",
          "items": {
              "type": "object",
              "properties": {
                  "kind": {"type": "string", "enum": EVENT_KINDS},
                  "text": {"type": "string"},
              },
              "required": ["text"],
          }},
      "changes": {
          "type": "array",
          "items": {"type": "object", "properties": _CHANGE_PROPS,
                    "required": ["type"]},
          "description": "本步所有具体实体状态改动，格式同 apply_changes.changes；无改动填 []"}},
     ["summary"])

_reg("glossary_add", "向世界专名表新增 1 个剧情必需的核心概念（每个世界最多新增 1 次，总数不超过 6）。"
     "仅在现有专名表与既有名称确实无法表达剧情时调用；优先复用已有专名与日常汉语。",
     {"term": {"type": "string", "description": "专名（2-8 个常见汉字）"},
      "meaning": {"type": "string", "description": "≤12 字通俗解释，不要堆砌生造词"}},
     ["term", "meaning"])

_reg("apply_changes", "把演化改动应用到世界（坐标是世界坐标，越界会被拒绝）。"
     "每条改动按 type 填对应字段：npc 用 name（既有 NPC 名，不是 id），object 用 id+desc"
     "（或 destroyed=true），memory 用 name+text，tile 用 x+y，relation 用 "
     "a_kind/a_name/b_kind/b_name/kind/整数 value。",
     {"changes": {
         "type": "array",
         "items": {"type": "object", "properties": _CHANGE_PROPS,
                   "required": ["type"]}}},
     ["changes"])

# ---- narration
_reg("narrate_fact", "把一条结构化引擎事实写成 20-50 字简体中文编年史。",
     {"fact_id": {"type": "integer", "description": "事实编号（见输入行首）"},
      "text": {"type": "string"}},
     ["fact_id", "text"])

# ---- story
_reg("propose_quest", "提出一条与当前地理、名录和世界大势挂钩的任务线。",
     {"title": {"type": "string"},
      "summary": {"type": "string"},
      "objective": {"type": "string"},
      "stakes": {"type": "string"},
      "hint": {"type": "string"},
      "refs": {
          "type": "array",
          "items": {
              "type": "object",
              "properties": {
                  "kind": {"type": "string",
                           "enum": ["npc", "nation", "object", "place", "zone", "chunk"]},
                  "name": {"type": "string"},
              },
              "required": ["kind", "name"],
          }},
      "ensure_entity": {
          "type": "array",
          "items": {
              "type": "object",
              "properties": {
                  "kind": {"type": "string", "enum": ["npc", "object"],
                           "description": "npc=人物（默认）；object=地点、建筑、器物等非人物实体"},
                  "name": {"type": "string"},
                  "race": {"type": "string", "description": "仅 kind=npc"},
                  "role": {"type": "string"},
                  "personality": {"type": "string", "description": "仅 kind=npc"},
                  "appearance": {"type": "string", "description": "仅 kind=npc"},
                  "desc": {"type": "string",
                           "description": "仅 kind=object：外观与用途描写"},
                  "dx": {"type": "integer"}, "dy": {"type": "integer"},
              },
              "required": ["name"],
          }}},
     ["title", "summary", "objective", "stakes", "hint", "refs"])


TASK_TOOL_NAMES: Dict[str, List[str]] = {
    "action": ["set_tile", "create_object", "destroy_object", "update_object",
               "move_object", "create_npc", "move_player", "set_npc", "world_misc",
               "define_rule", "remove_rule", "apply_rule", "apply_code",
               "set_cost_hours", "register_action"],
    "dialogue": ["npc_reaction", "remember", "update_relation", "update_quest"],
    "evolve": ["report_evolution", "apply_changes", "glossary_add"],
    "narrate": ["narrate_fact"],
    "story": ["propose_quest"],
}


def task_group(task: str) -> str:
    task = str(task or "")
    if task.startswith("evolve"):
        return "evolve"
    return task


def tools_for_task(task: str) -> List[dict]:
    """Return schema list in fixed order (stable prefix for prompt caching)."""
    group = task_group(task)
    return [_TOOL_DEFS[name] for name in TASK_TOOL_NAMES.get(group, [])]


def core_effect_to_tool(eff: str) -> str:
    """Map an effect op to the tool that accepts the same fields."""
    if eff in ("set_tile", "create_object", "destroy_object", "move_object",
               "create_npc", "move_player", "set_npc"):
        return eff
    return "world_misc"


def coerce_rule_value(key: str, raw: Any) -> Any:
    """Coerce a schema-string rule value back to the rule's declared type."""
    canonical = resolve_rule_key(str(key)) or str(key)
    default = DEFAULTS.get(canonical)
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if isinstance(default, list):
        if text.startswith("["):
            try:
                import json
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, TypeError):
                pass
        if not text:
            return []
        import re
        return [p for p in re.split(r"[,，、\s]+", text) if p]
    if isinstance(default, bool):
        if text.lower() in ("true", "1", "yes", "是"):
            return True
        if text.lower() in ("false", "0", "no", "否"):
            return False
        return raw
    if isinstance(default, int):
        try:
            num = float(text)
            if not math.isfinite(num):
                return raw
            return int(num)
        except (TypeError, ValueError, OverflowError):
            return raw
    if isinstance(default, float):
        try:
            num = float(text)
            return num if math.isfinite(num) else raw
        except (TypeError, ValueError, OverflowError):
            return raw
    return raw


class ToolBox:
    """Per-world dispatcher shared by ActionResolver/Narrator/EvolutionEngine."""

    def __init__(self, store, wm, rules=None, actions=None, evolution=None,
                 narrator=None, logger=None):
        self.store = store
        self.wm = wm
        self.rules = rules
        self.actions = actions
        self.evolution = evolution
        self.narrator = narrator
        self.logger = logger
        self.audit: List[dict] = []

    # ------------------------------------------------------------------ audit
    def _record(self, task: str, tool: str, call_id: str, status: str,
                detail: str = "", args: Optional[dict] = None) -> None:
        rec = {"task": task, "tool": tool, "id": call_id, "status": status,
               "detail": str(detail or "")[:240]}
        if args is not None:
            rec["args"] = {k: v for k, v in args.items()
                           if k in ("op", "key", "name", "terrain", "kind", "x", "y",
                                    "dx", "dy", "id", "fact_id", "action")}
        self.audit.append(rec)
        del self.audit[:-300]
        if self.logger:
            level = self.logger.info if status == "ok" else self.logger.warning
            level("tool %s(%s): %s %s", tool, task, status, rec["detail"])

    def audit_snapshot(self, limit: int = 20) -> List[dict]:
        return list(self.audit[-limit:])

    # ------------------------------------------------------ action conversion
    @staticmethod
    def _looks_like_meta_action_narrative(text: Any) -> bool:
        """True when the model's 'narrative' is really a tool-use plan.

        Live runs produced content like "我先处理这次行动的各个效果：让蒋冻指
        带路……" which was then stored as the player's world event, exposing the
        planning preamble as in-world history and contradicting what the effect
        tools actually applied.
        """
        raw = str(text or "").strip()
        if not raw:
            return False
        # Action prose is addressed to the player as "你"; any third-person
        # "玩家" is the model analysing the situation instead of narrating it.
        if "玩家" in raw:
            return True
        # Coordinates / offsets are planning artifacts, never story prose.
        if re.search(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)", raw):
            return True
        if "dx=" in raw or "dy=" in raw:
            return True
        strong = (
            "修正方案", "重新审视", "重新考虑", "重新判断", "先移动", "先靠近",
            "再执行", "再调用", "工具调用", "效果工具", "根据现场", "现场信息",
            "空白格", "可通行格", "目标格", "相对偏移", "实际距离", "动作核心",
            "无法直接踏入", "应该可以通行", "在3格范围内", "在 3 格范围内",
            "在4格范围内", "在 4 格范围内",
            "可行性", "让我重新",
        )
        if any(h in raw for h in strong):
            return True
        head = raw[:90]
        hints = ("效果", "工具", "调用", "生成", "处理", "判断", "可行性",
                 "确认", "系统", "参数", "动作")
        if re.match(r"^(?:好的[，,。\s]*)?(?:我先|让我|我来|我需要|接下来我|首先我|"
                    r"先让我|先确认|先判断|先处理)", head):
            if any(h in head for h in hints):
                return True
        if "各个效果" in head or ("这次行动" in head and "效果" in head):
            return True
        return False

    def action_to_program(self, response: dict, player) -> Tuple[dict, Dict[str, str]]:
        """Convert native action tool calls into the legacy program dict.

        Returns ``(program, errors_by_call_id)``.  Structural errors (unknown
        tool, invalid rule/code, bad register) are reported per call so the
        caller can feed them back with ``role:"tool"`` once.
        """
        calls = _iter_tool_calls(response)
        content = _response_content(response)
        effects: List[dict] = []
        effect_ids: List[str] = []
        patches: List[dict] = []
        patch_ids: List[str] = []
        errors: Dict[str, str] = {}
        register_spec: Optional[dict] = None
        register_id = ""
        cost_hours: Optional[float] = None

        for call in calls:
            cid = str(call.get("id") or "")
            name = str(call.get("name") or "")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            fields = _ACTION_TEXT_FIELDS.get(name)
            if fields:
                field, word = _first_english_leak(fields, args)
                if field:
                    msg = (f"{name}.{field} 夹带英文「{word}」；所有自然语言字段"
                           "只能使用简体中文，请改写后重新调用")
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
            if name in ("set_tile", "create_object", "destroy_object", "update_object",
                        "move_object", "create_npc", "move_player", "set_npc"):
                if name == "set_tile":
                    terr = normalize(str(args.get("terrain") or ""))
                    wording = (str(args.get("name") or "")
                               + str(args.get("desc") or ""))
                    if is_solid(terr) and any(w in wording for w in _PASSAGE_WORDS):
                        msg = (f"set_tile 把地形设成 {terr} 会挡住去路（{terr} 是实心地形），"
                               "与要开出可通行豁口/坑道/入口的描述矛盾；请改用 road、ruins、"
                               "hill、grass 等可通行地形并保留 name/desc 说明，"
                               "只有确实要封死通路或挖竖井时才使用 cave 等实心地形")
                        errors[cid] = msg
                        self._record("action", name, cid, "rejected", msg, args)
                        continue
                eff = dict(args)
                eff["op"] = name
                effects.append(eff)
                effect_ids.append(cid)
                self._record("action", name, cid, "ok", "effect queued", args)
            elif name == "world_misc":
                op = str(args.get("op") or "").strip()
                if op not in MISC_OPS:
                    msg = f"world_misc 不支持的 op={op!r}"
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
                if op == "memory" and not str(
                        args.get("npc") or args.get("name") or "").strip():
                    msg = ("world_misc memory 必须用 npc 指定记住这件事的 NPC 名字；"
                           "玩家自己的见闻只写进 event，不要写入 NPC 记忆")
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
                if op == "event":
                    skip = time_skip_claim(str(args.get("text") or ""))
                    if skip:
                        msg = (f"world_misc.event 的文本声称「{skip}」这类时间跳跃或"
                               "长年流逝，但本回合真实时间只会按动作耗时推进数小时；"
                               "不能把未发生的时间跳跃写进事件，请改写事件内容")
                        errors[cid] = msg
                        self._record("action", name, cid, "rejected", msg, args)
                        continue
                eff = dict(args)
                eff["op"] = op
                effects.append(eff)
                effect_ids.append(cid)
                self._record("action", name, cid, "ok", f"effect {op} queued", args)
            elif name == "apply_rule":
                key = str(args.get("key") or "").strip()
                canonical = resolve_rule_key(key)
                if canonical is None:
                    msg = f"未知规则 {key}"
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
                value = coerce_rule_value(canonical, args.get("value"))
                ok, msg = self.rules.validate_rule(canonical, value)
                if not ok:
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
                patches.append({"kind": "rule", "key": canonical, "value": value,
                                "reason": str(args.get("reason") or "")})
                patch_ids.append(cid)
                self._record("action", name, cid, "ok",
                             f"{canonical}={value!r}", args)
            elif name == "apply_code":
                source = str(args.get("source") or "").strip()
                err = validate_code(source, extra_names={"api"}) if source else "source 不能为空"
                if err:
                    errors[cid] = err
                    self._record("action", name, cid, "rejected", err, args)
                    continue
                patch = {"kind": "code", "source": source,
                         "reason": str(args.get("reason") or "")}
                if args.get("name"):
                    patch["name"] = str(args.get("name") or "")
                patches.append(patch)
                patch_ids.append(cid)
                self._record("action", name, cid, "ok", "code patch queued", args)
            elif name == "define_rule":
                rname = str(args.get("name") or "").strip()[:24]
                trigger = str(args.get("trigger") or "").strip().lower()
                source = str(args.get("code") or args.get("source") or "").strip()
                desc = str(args.get("description") or "").strip()[:160]
                reason = str(args.get("reason") or "").strip()
                err = ""
                if not rname:
                    err = "define_rule 缺少 name（规则短名）"
                elif trigger not in SIM_TRIGGERS:
                    err = (f"define_rule.trigger={trigger!r} 无效，"
                           f"可用：{', '.join(SIM_TRIGGERS)}")
                else:
                    err = self.rules.sim_rule_slot_error(rname)
                if not err:
                    ok, msg = self.rules.validate_sim_rule(trigger, source)
                    if not ok:
                        err = "define_rule 代码不符合沙箱要求：" + msg
                if err:
                    errors[cid] = err
                    self._record("action", name, cid, "rejected", err, args)
                    continue
                patch = {"kind": "simrule", "name": rname, "trigger": trigger,
                         "description": desc or ("自定义规则「" + rname + "」"),
                         "source": source, "reason": reason}
                patches.append(patch)
                patch_ids.append(cid)
                self._record("action", name, cid, "ok",
                             f"simrule {rname}[{trigger}] queued", args)
            elif name == "remove_rule":
                rname = str(args.get("name") or "").strip()[:24]
                if not rname:
                    err = "remove_rule 缺少 name（要解除的规则名）"
                elif not self.rules.has_sim_rule(rname):
                    active = "、".join(r["name"] for r in self.rules.list_sim_rules()) or "（无）"
                    err = f"没有名为「{rname}」的自定义规则（现有：{active}）"
                else:
                    err = ""
                if err:
                    errors[cid] = err
                    self._record("action", name, cid, "rejected", err, args)
                    continue
                patches.append({"kind": "remove_simrule", "name": rname,
                                "reason": str(args.get("reason") or "")})
                patch_ids.append(cid)
                self._record("action", name, cid, "ok", f"remove simrule {rname}", args)
            elif name == "set_cost_hours":
                try:
                    raw_cost = float(args.get("cost_hours"))
                    if not math.isfinite(raw_cost):
                        raise ValueError("non-finite")
                    cost_hours = max(0.0, min(24.0, raw_cost))
                except (TypeError, ValueError, OverflowError):
                    msg = "set_cost_hours.cost_hours 需要数字"
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
                self._record("action", name, cid, "ok", f"cost={cost_hours}", args)
            elif name == "register_action":
                aname = str(args.get("name") or "").strip()
                title = str(args.get("title") or aname).strip()
                if not aname:
                    msg = "register_action 缺少 name"
                    errors[cid] = msg
                    self._record("action", name, cid, "rejected", msg, args)
                    continue
                register_spec = {
                    "name": aname[:24],
                    "title": title[:40],
                    "description": str(args.get("description") or title)[:200],
                }
                if args.get("cost_hours") is not None:
                    register_spec["cost_hours"] = args.get("cost_hours")
                register_id = cid
            else:
                msg = f"未知工具 {name}"
                errors[cid] = msg
                self._record("action", name, cid, "rejected", msg, args)

        # ``update_object`` cannot make a solid tile walkable on its own.  In
        # live play the model "pried open" a wall-mounted barricade object
        # (solid:false + desc saying a narrow path was cleared) while the tile
        # itself stayed mountain, so the narrative promised a passage that the
        # movement rules still blocked.  Unless the same program changes that
        # exact tile to non-solid terrain, reject the misleading claim and tell
        # the model which coordinates to set_tile.
        passable_tiles = set()
        for eff in effects:
            if str(eff.get("op") or "") != "set_tile":
                continue
            terr = normalize(str(eff.get("terrain") or ""))
            if not is_solid(terr):
                try:
                    passable_tiles.add((int(eff.get("x")), int(eff.get("y"))))
                except (TypeError, ValueError):
                    continue
        drop = set()
        for idx, eff in enumerate(effects):
            if str(eff.get("op") or "") != "update_object":
                continue
            try:
                oid = int(eff.get("id"))
            except (TypeError, ValueError):
                continue
            obj = self.store.get_object(oid)
            if not obj:
                continue
            coord = (int(obj["x"]), int(obj["y"]))
            tile = self.store.get_tile(self.wm.world_id, coord[0], coord[1])
            if not tile or not is_solid(tile.get("terrain") or ""):
                continue
            wording = str(eff.get("desc") or "") + str(eff.get("name") or "")
            if not any(w in wording for w in _CLEAR_PASSAGE_WORDS):
                continue
            if coord in passable_tiles:
                continue
            cid = effect_ids[idx] if idx < len(effect_ids) else ""
            msg = (f"物体「{obj.get('name') or oid}」所在格 ({coord[0]},{coord[1]}) 的"
                   f"地形仍是 {tile.get('terrain')}（实心、阻挡通行），单靠 update_object "
                   "把物体改成可通过并不会让这一格能走；请同时调用 set_tile 把 "
                   f"({coord[0]},{coord[1]}) 改成 road、ruins、hill、grass 等可通行地形"
                   "并保留描述，才能真正清开通道")
            errors[cid] = msg
            self._record("action", "update_object", cid, "rejected", msg, eff)
            drop.add(idx)
        if drop:
            effects = [e for i, e in enumerate(effects) if i not in drop]
            effect_ids = [c for i, c in enumerate(effect_ids) if i not in drop]

        # A negative grant means handing an item to an NPC, but the model may
        # omit npc/name on the grant and name the recipient only in sibling
        # set_npc / relation calls.  Propagate that recipient so the effect
        # layer records the gift in the NPC's memory instead of losing it.
        gift_target = ""
        for eff in effects:
            op = str(eff.get("op") or "")
            if op == "set_npc":
                gift_target = str(eff.get("name") or eff.get("npc") or "").strip()
                if gift_target:
                    break
            elif op == "relation":
                for kk, nk in (("a_kind", "a_name"), ("b_kind", "b_name")):
                    nm = str(eff.get(nk) or "").strip()
                    if (str(eff.get(kk) or "").lower() == "npc"
                            and nm and nm not in ("旅人", "玩家", "你", "自己")):
                        gift_target = nm
                        break
                if gift_target:
                    break
        if gift_target:
            for eff in effects:
                if str(eff.get("op") or "") != "grant":
                    continue
                if str(eff.get("npc") or eff.get("name") or "").strip():
                    continue
                try:
                    qty = int(eff.get("qty", 1) or 1)
                except (TypeError, ValueError):
                    qty = 1
                if qty < 0:
                    eff["npc"] = gift_target

        new_action = None
        if register_spec is not None:
            if not effects:
                msg = "register_action 需要与至少一个动作效果工具同时调用"
                errors[register_id] = msg
                self._record("action", "register_action", register_id, "rejected", msg)
            else:
                register_spec["effects"] = [dict(e) for e in effects]
                new_action = register_spec
                self._record("action", "register_action", register_id, "ok",
                             f"{register_spec['name']} ({len(effects)} effects)")

        skip_claim = time_skip_claim(content)
        if skip_claim:
            msg = (f"动作叙事正文声称「{skip_claim}」这类时间跳跃或长年流逝，"
                   "但自由动作真实耗时最多只有数小时；请按真实耗时改写结果画面，"
                   "不要写过了多年、百年、万年或季节轮转百次")
            if calls:
                first_id = str(calls[0].get("id") or "")
                prev = errors.get(first_id)
                errors[first_id] = (prev + "；" + msg) if prev else msg
            else:
                errors["__narrative__"] = msg
            self._record("action", "narrative", "__narrative__", "rejected", msg, {})

        narr_hits = english_words(content)
        if narr_hits:
            msg = (f"动作叙事正文夹带英文「{narr_hits[0]}」；叙事正文只能使用简体中文，"
                   "请改写后重新回答")
            if calls:
                first_id = str(calls[0].get("id") or "")
                prev = errors.get(first_id)
                errors[first_id] = (prev + "；" + msg) if prev else msg
            else:
                errors["__narrative__"] = msg
            self._record("action", "narrative", "__narrative__", "rejected", msg, {})

        effective = bool(effects or patches or new_action is not None)
        # A rejected register_action or a lone set_cost_hours is not an action:
        # treating any tool call as feasible produced a fake "你照做了。" with
        # no effect and polluted the event history.
        feasible = bool(calls) and effective
        # Never force a second tool-call round merely because the model left
        # the prose empty: the retry often re-emits only a subset of the
        # accepted tool calls (e.g. dropping the negative grant), silently
        # corrupting the action.  If an event effect already carries the
        # narrative text, let it speak instead of inventing "你照做了。".
        meta_narrative = self._looks_like_meta_action_narrative(content)
        if meta_narrative:
            self._record("action", "narrative", "__narrative__", "rejected",
                         "叙事正文是工具使用计划而非结果画面", {})
        has_event_text = any(
            isinstance(e, dict) and str(e.get("op") or "").strip() == "event"
            and str(e.get("text") or "").strip() for e in effects)
        narrative_auto = False
        if content.strip() and not meta_narrative:
            narrative = content
        elif feasible and has_event_text:
            narrative = ""
        elif feasible:
            narrative = self._fallback_action_narrative(effects, patches, new_action)
            narrative_auto = True
        else:
            narrative = "你尝试了一下，但没有成功。"
        program: Dict[str, Any] = {
            "feasible": feasible,
            "narrative": narrative,
            "effects": effects if feasible else [],
            "patches": patches if feasible else [],
        }
        if narrative_auto:
            program["narrative_auto"] = True
        if patches:
            program["patch"] = patches[0]
        if new_action is not None:
            program["new_action"] = new_action
            program["action"] = new_action["name"]
        if cost_hours is not None:
            program["cost_hours"] = cost_hours
        program["tool_calls"] = len(calls)
        return program, errors

    @staticmethod
    def _fallback_action_narrative(effects: list, patches: list,
                                   new_action: Optional[dict]) -> str:
        """Describe what actually happened when the model omitted prose.

        Better than a blank "你照做了。" that hides whether anything changed;
        every clause mirrors a concrete effect that will really be applied.
        """
        parts: List[str] = []
        for eff in effects:
            if not isinstance(eff, dict):
                continue
            op = str(eff.get("op") or "").strip()
            if op == "grant":
                item = str(eff.get("item") or "东西")
                try:
                    qty = int(eff.get("qty", 1) or 1)
                except (TypeError, ValueError):
                    qty = 1
                if qty >= 0:
                    parts.append(f"获得「{item}」x{qty}")
                else:
                    parts.append(f"交出「{item}」x{-qty}")
            elif op == "create_object":
                parts.append(f"造出「{eff.get('name') or '东西'}」")
            elif op == "move_object":
                parts.append(f"移动了「{eff.get('name') or '物件'}」")
            elif op == "destroy_object":
                parts.append("移除了一个物件")
            elif op == "update_object":
                parts.append("改变了既有物件的现状")
            elif op == "set_tile":
                parts.append("改变了脚下地形")
            elif op == "move_player":
                try:
                    dx = int(eff.get("dx", 0) or 0)
                    dy = int(eff.get("dy", 0) or 0)
                except (TypeError, ValueError):
                    dx = dy = 0
                way = ""
                if dy < 0:
                    way += "北"
                elif dy > 0:
                    way += "南"
                if dx > 0:
                    way += "东"
                elif dx < 0:
                    way += "西"
                if way:
                    parts.append(f"向{way}挪了一步")
            elif op in ("damage_player", "heal_player"):
                parts.append("身体有了变化")
        if patches:
            sim_names = [str(p.get("name") or "").strip()
                         for p in patches
                         if isinstance(p, dict) and p.get("kind") == "simrule"]
            sim_names = [n for n in sim_names if n]
            if sim_names:
                parts.append("让新规则「" + "、".join(sim_names) + "」从此自动生效")
            removed = [str(p.get("name") or "").strip()
                       for p in patches
                       if isinstance(p, dict) and p.get("kind") == "remove_simrule"]
            removed = [n for n in removed if n]
            if removed:
                parts.append("解除了规则「" + "、".join(removed) + "」")
            if any(str(p.get("kind") or "") in ("rule", "hook", "code")
                   for p in patches if isinstance(p, dict)):
                parts.append("改写了世界法则")
        if new_action:
            parts.append(f"学会了动作「{new_action.get('title') or new_action.get('name') or '动作'}」")
        if not parts:
            return "你完成了这个动作。"
        return "你" + "，".join(parts) + "。"

    # ----------------------------------------------------- evolution convert
    def _existing_relation(self, a_kind: str, a_name: str,
                           b_kind: str, b_name: str) -> Optional[dict]:
        """Look up an existing edge so partial relation updates keep kind/value."""
        wm = getattr(self, "wm", None)
        wid = getattr(wm, "world_id", None) if wm is not None else None
        if wid is None or not getattr(self, "store", None):
            return None
        try:
            row = self.store.conn.execute(
                "SELECT kind, value, note FROM relations WHERE world_id=? AND ("
                "((a_kind=? AND a_name=? AND b_kind=? AND b_name=?) OR "
                "(a_kind=? AND a_name=? AND b_kind=? AND b_name=?))) LIMIT 1",
                (wid, a_kind, a_name, b_kind, b_name,
                 b_kind, b_name, a_kind, a_name)).fetchone()
        except Exception:  # noqa: BLE001 - best-effort recovery
            return None
        return dict(row) if row else None

    def evolve_to_data(self, response: dict,
                       require_report: bool = True) -> Tuple[dict, Dict[str, str]]:
        """Normalise and validate tool calls for evolution.

        ``report_evolution`` may carry ``changes`` directly: that single-call
        form is what local models actually manage to emit.  Separate
        ``apply_changes`` calls (mock fixtures, two-phase follow-up) are merged
        into the same list.  Invalid individual changes are rejected with a
        human-readable message so the feedback round can repair them instead
        of silently dropping them in the engine.
        """
        calls = _iter_tool_calls(response)
        data: Dict[str, Any] = {}
        changes: List[dict] = []
        errors: Dict[str, str] = {}
        allowed_types = {"new_object", "new_npc", "npc", "object", "tile",
                         "relation", "memory", "patch", "nation"}

        def _take_changes(raw: Any, label: str) -> Tuple[List[dict], List[str]]:
            if not isinstance(raw, list):
                return [], [f"{label} 必须是数组"]
            accepted: List[dict] = []
            problems: List[str] = []
            for idx, item in enumerate(raw):
                pos = f"第{idx + 1}条"
                if not isinstance(item, dict):
                    problems.append(f"{pos}改动不是对象")
                    continue
                ch = dict(item)
                ctype = str(ch.get("type") or "").strip()
                if not ctype:
                    problems.append(f"{pos}改动缺少 type")
                    continue
                if ctype not in allowed_types:
                    problems.append(f"{pos}改动类型 {ctype} 不受支持")
                    continue
                if ctype == "npc":
                    if not ch.get("name") and ch.get("id") is not None:
                        try:
                            row = self.store.get_npc(int(ch["id"]))
                        except (TypeError, ValueError, OverflowError):
                            row = None
                        if row:
                            ch["name"] = row.get("name")
                elif ctype == "object":
                    # local models often put the new state in ``note``; accept
                    # it as the description rather than losing the change
                    if not ch.get("desc"):
                        for alt in ("detail", "note"):
                            val = str(ch.get(alt) or "").strip()
                            if val:
                                ch["desc"] = val
                                break
                    if ch.get("id") is None:
                        problems.append(f"{pos} object 改动缺少 id（既有物体编号）")
                        continue
                    if not (ch.get("desc") or ch.get("destroyed")
                            or ch.get("hp") is not None):
                        problems.append(
                            f"{pos} object #{ch.get('id')} 没有有效字段："
                            "请填写 desc（更新后的现状）或 destroyed=true，不能只写 note/reason")
                        continue
                elif ctype == "relation":
                    for key in ("a_kind", "b_kind"):
                        ch[key] = str(ch.get(key) or "").strip().lower()
                    for key in ("a_name", "b_name"):
                        ch[key] = str(ch.get(key) or "").strip()
                    if (ch["a_kind"] not in ("nation", "npc")
                            or ch["b_kind"] not in ("nation", "npc")):
                        problems.append(f"{pos} relation 的 a_kind/b_kind 必须是 npc 或 nation")
                        continue
                    if not ch["a_name"] or not ch["b_name"]:
                        problems.append(f"{pos} relation 需要 a_name 与 b_name")
                        continue
                    if not ch.get("note") and ch.get("reason"):
                        ch["note"] = ch.get("reason")
                    if not str(ch.get("kind") or "").strip():
                        for alt in ("relation_kind", "relation"):
                            alt_val = str(ch.get(alt) or "").strip()
                            if alt_val:
                                ch["kind"] = alt_val
                                break
                    if not str(ch.get("kind") or "").strip() or ch.get("value") is None:
                        existing = self._existing_relation(
                            ch["a_kind"], ch["a_name"], ch["b_kind"], ch["b_name"])
                        if existing:
                            if not str(ch.get("kind") or "").strip():
                                ch["kind"] = str(existing.get("kind") or "").strip()
                            if ch.get("value") is None:
                                ch["value"] = existing.get("value", 0)
                    if not str(ch.get("kind") or "").strip():
                        problems.append(
                            f"{pos} relation 缺少 kind（盟友/敌对/贸易/债主/亲属/师徒/世仇）")
                        continue
                    try:
                        if isinstance(ch.get("value"), bool):
                            raise ValueError
                        val = int(ch.get("value"))
                    except (TypeError, ValueError, OverflowError):
                        problems.append(
                            f"{pos} relation.value 必须是 -5 到 5 的整数，不能填整句说明")
                        continue
                    ch["value"] = max(-5, min(5, val))
                elif ctype == "memory":
                    if not ch.get("name") and ch.get("npc"):
                        ch["name"] = ch["npc"]
                    if not str(ch.get("text") or "").strip():
                        for alt in ("note", "reason", "content"):
                            alt_val = str(ch.get(alt) or "").strip()
                            if alt_val:
                                ch["text"] = alt_val
                                break
                        if not str(ch.get("text") or "").strip() and isinstance(ch.get("set"), dict):
                            alt_val = str(ch["set"].get("summary") or "").strip()
                            if alt_val:
                                ch["text"] = alt_val
                    if not str(ch.get("name") or "").strip() or not str(ch.get("text") or "").strip():
                        problems.append(f"{pos} memory 需要既有NPC的 name 与 text")
                        continue
                elif ctype == "tile":
                    if ch.get("x") is None or ch.get("y") is None:
                        problems.append(f"{pos} tile 改动需要 x 与 y（世界坐标）")
                        continue
                elif ctype == "patch":
                    target = str(ch.get("patch_kind") or ch.get("target_kind") or "rule")
                    if target == "rule":
                        ch["value"] = coerce_rule_value(str(ch.get("key") or ""),
                                                        ch.get("value"))
                accepted.append(ch)
            return accepted, problems

        for call in calls:
            cid = str(call.get("id") or "")
            name = str(call.get("name") or "")
            raw_args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            args = _normalize_evolve_args(name, raw_args)
            if name in ("report_evolution", "glossary_add", "apply_changes"):
                leak_field, leak_word = _evolve_english_leak(name, args)
                if leak_field:
                    msg = _english_error(name, leak_field, leak_word)
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                    continue
            if name == "report_evolution":
                if "_raw" in args:
                    msg = "report_evolution 的参数 JSON 被截断，请精简文本后重新调用"
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                    continue
                has_content = any(
                    args.get(k) not in (None, "", [], {})
                    for k in ("summary", "history", "weather", "era", "events"))
                if not has_content and not isinstance(args.get("changes"), list):
                    msg = "report_evolution 至少需要 summary 或 events，请填写后重新调用"
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                    continue
                for key in ("summary", "history", "weather", "era"):
                    if args.get(key) is not None:
                        data[key] = str(args.get(key) or "")
                events = args.get("events")
                if isinstance(events, list):
                    data["events"] = [ev for ev in events if isinstance(ev, dict)]
                nested_ok: List[dict] = []
                nested_problems: List[str] = []
                if args.get("changes") is not None:
                    if isinstance(args.get("changes"), list):
                        nested_ok, nested_problems = _take_changes(
                            args.get("changes"), "report_evolution.changes ")
                        changes.extend(nested_ok)
                    else:
                        nested_problems = ["report_evolution.changes 必须是数组"]
                if nested_problems:
                    msg = "；".join(nested_problems)
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                else:
                    detail = "reported"
                    if nested_ok:
                        detail += f", {len(nested_ok)} changes queued"
                    self._record("evolve", name, cid, "ok", detail, args)
            elif name == "glossary_add":
                term = str(args.get("term") or args.get("name") or "").strip().strip("「」『』\"'")[:16]
                meaning = str(args.get("meaning") or args.get("desc") or
                              args.get("explanation") or "").strip()
                world = (self.store.get_world(getattr(self.wm, "world_id", None))
                         if getattr(self.wm, "world_id", None) is not None else None) or {}
                wdata = world.get("data") or {}
                raw_gl = wdata.get("glossary")
                existing = ({} if looks_like_terrain_labels(raw_gl)
                            else normalize_glossary(raw_gl))
                added_list = list(wdata.get("glossary_added") or [])
                pending = 1 if isinstance(data.get("glossary_add"), dict) else 0
                msg = ""
                if not term or not meaning:
                    msg = "glossary_add 需要非空的 term 与 meaning"
                elif len(meaning) > MAX_MEANING_CHARS:
                    msg = f"专名「{term}」的解释超过 {MAX_MEANING_CHARS} 字（{len(meaning)} 字）"
                elif len(added_list) + pending >= GLOSSARY_ADD_LIMIT:
                    msg = "本世界已新增过专名，每个世界最多通过 glossary_add 新增 1 个"
                elif len(existing) >= MAX_GLOSSARY + GLOSSARY_ADD_LIMIT:
                    msg = f"专名表已达上限（{MAX_GLOSSARY + GLOSSARY_ADD_LIMIT} 个），不能再新增"
                elif term in existing or term == str((data.get("glossary_add") or {}).get("term") or ""):
                    msg = f"专名「{term}」已在专名表中"
                else:
                    preset = get_genre(prompts.world_field(world, "genre", ""))
                    if preset:
                        hits = [r for r in preset.get("forbidden_roots") or []
                                if r and (r in term or r in meaning)]
                        if hits:
                            msg = f"专名或解释包含禁用词根「{hits[0]}」"
                if msg:
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                else:
                    data["glossary_add"] = {"term": term, "meaning": meaning}
                    self._record("evolve", name, cid, "ok",
                                 f"glossary_add queued: {term}={meaning}", args)
            elif name == "apply_changes":
                raw = args.get("changes")
                if not isinstance(raw, list):
                    msg = "apply_changes.changes 必须是数组"
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                    continue
                accepted, problems = _take_changes(raw, "apply_changes.changes ")
                changes.extend(accepted)
                if problems:
                    msg = "；".join(problems) + f"（已接受 {len(accepted)} 条，修正被拒条目后重新调用）"
                    errors[cid] = msg
                    self._record("evolve", name, cid, "rejected", msg, args)
                else:
                    self._record("evolve", name, cid, "ok",
                                 f"{len(accepted)} changes queued", args)
            else:
                msg = f"未知工具 {name}"
                errors[cid] = msg
                self._record("evolve", name, cid, "rejected", msg, args)
        if (require_report and calls
                and not any(str(c.get("name") or "") == "report_evolution" for c in calls)):
            errors["__missing_report__"] = (
                "缺少 report_evolution 调用：请同时调用 report_evolution 上报更新后的 "
                "summary/history/weather/events")
        if changes:
            data["changes"] = changes
        return data, errors

    # ------------------------------------------------------ dialogue convert
    def dialogue_to_data(self, response: dict) -> Tuple[dict, Dict[str, str]]:
        calls = _iter_tool_calls(response)
        content = _response_content(response)
        data: Dict[str, Any] = {
            "reply": content or "……",
            "mood": "",
            "action": "none",
            "action_data": {},
            "memories": [],
            "relation_changes": [],
        }
        errors: Dict[str, str] = {}
        for call in calls:
            cid = str(call.get("id") or "")
            name = str(call.get("name") or "")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if name in ("remember", "update_relation", "update_quest"):
                leak_field, leak_word = _dialogue_english_leak(name, args)
                if leak_field:
                    msg = _english_error(name, leak_field, leak_word)
                    errors[cid] = msg
                    self._record("dialogue", name, cid, "rejected", msg, args)
                    continue
            if name == "npc_reaction":
                action = str(args.get("action") or "none")
                if action not in REACTION_ACTIONS:
                    msg = f"未知 action={action!r}"
                    errors[cid] = msg
                    self._record("dialogue", name, cid, "rejected", msg, args)
                    continue
                data["action"] = action
                data["mood"] = str(args.get("mood") or "")
                self._record("dialogue", name, cid, "ok",
                             f"mood={data['mood'] or '未变'} action={action}", args)
            elif name == "remember":
                text = str(args.get("text") or "").strip()
                if not text:
                    msg = "remember.text 不能为空"
                    errors[cid] = msg
                    self._record("dialogue", name, cid, "rejected", msg, args)
                    continue
                if claims_player_handover(text):
                    msg = ("记忆文本声称已把物品交给/递给玩家，但对话无法实际转移物品；"
                           "只能记录口头信息或承诺，不得把未发生的事写成记忆")
                    errors[cid] = msg
                    self._record("dialogue", name, cid, "rejected", msg, args)
                    continue
                data["memories"].append({
                    "kind": str(args.get("kind") or "fact"),
                    "about": str(args.get("about") or ""),
                    "text": text,
                })
                self._record("dialogue", name, cid, "ok", text[:60], args)
            elif name == "update_relation":
                try:
                    val = int(args.get("value") or 0)
                except (TypeError, ValueError, OverflowError):
                    val = 0
                rel_note = str(args.get("note") or "")
                if claims_player_handover(rel_note):
                    msg = ("关系备注声称已向玩家交付物品，但对话无法实际转移物品；"
                           "请只描述态度、关系变化或口头承诺，实际交付须由玩家用 do 动作完成")
                    errors[cid] = msg
                    self._record("dialogue", name, cid, "rejected", msg, args)
                    continue
                data["relation_changes"].append({
                    "kind": str(args.get("kind") or "中立"),
                    "value": max(-5, min(5, val)),
                    "note": rel_note,
                })
                self._record("dialogue", name, cid, "ok",
                             f"{args.get('kind')} {val}", args)
            elif name == "update_quest":
                title = str(args.get("title") or "").strip()
                if not title:
                    msg = "update_quest.title 不能为空"
                    errors[cid] = msg
                    self._record("dialogue", name, cid, "rejected", msg, args)
                    continue
                data["action"] = "quest"
                data["action_data"] = {
                    "quest_title": title,
                    "quest_summary": str(args.get("summary") or ""),
                }
                self._record("dialogue", name, cid, "ok", title[:40], args)
            else:
                msg = f"未知工具 {name}"
                errors[cid] = msg
                self._record("dialogue", name, cid, "rejected", msg, args)
        reply_hits = english_words(content)
        reply_msgs: List[str] = []
        if reply_hits:
            reply_msgs.append(
                f"回复正文夹带英文「{reply_hits[0]}」；NPC 台词只能使用简体中文，"
                "请改写后重新回答")
        if claims_player_handover(content):
            reply_msgs.append(
                "回复正文声称已把物品递给/交给玩家，但对话无法真正转移物品（背包不会改变）；"
                "禁止描写把东西递过去、让对方收下或“拿着”等已交付动作，"
                "只能口头许诺、说明或指点，实际交付须由玩家用 do 动作完成；请改写回复后重新回答")
        if reply_msgs:
            msg = "；".join(reply_msgs)
            if calls:
                first_id = str(calls[0].get("id") or "")
                prev = errors.get(first_id)
                errors[first_id] = (prev + "；" + msg) if prev else msg
            else:
                errors["__reply__"] = msg
            self._record("dialogue", "reply", "__reply__", "rejected", msg, {})
        return data, errors

    # ------------------------------------------------------- narrate convert
    def narrate_to_lines(self, response: dict,
                         valid_ids: List[int]) -> Tuple[List[dict], Dict[str, str]]:
        valid = set(int(x) for x in valid_ids)
        lines: List[dict] = []
        errors: Dict[str, str] = {}
        seen = set()
        for call in _iter_tool_calls(response):
            cid = str(call.get("id") or "")
            name = str(call.get("name") or "")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if name != "narrate_fact":
                msg = f"未知工具 {name}"
                errors[cid] = msg
                self._record("narrate", name, cid, "rejected", msg, args)
                continue
            try:
                fid = int(args.get("fact_id"))
            except (TypeError, ValueError, OverflowError):
                msg = f"fact_id 无效：{args.get('fact_id')!r}"
                errors[cid] = msg
                self._record("narrate", name, cid, "rejected", msg, args)
                continue
            if fid not in valid:
                msg = f"fact_id={fid} 不在待叙述事实集合 {sorted(valid)} 中"
                errors[cid] = msg
                self._record("narrate", name, cid, "rejected", msg, args)
                continue
            text = str(args.get("text") or "").strip()
            if not text or fid in seen:
                msg = "text 为空或重复 fact_id"
                errors[cid] = msg
                self._record("narrate", name, cid, "rejected", msg, args)
                continue
            hits = english_words(text)
            if hits:
                msg = (f"narrate_fact.text 夹带英文「{hits[0]}」；编年史只能使用简体中文，"
                       "请改写后重新调用")
                errors[cid] = msg
                self._record("narrate", name, cid, "rejected", msg, args)
                continue
            seen.add(fid)
            lines.append({"i": fid, "text": text})
            self._record("narrate", name, cid, "ok", text[:60], args)
        return lines, errors

    # --------------------------------------------------------- story convert
    def story_to_data(self, response: dict) -> Tuple[dict, Dict[str, str]]:
        data: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        for call in _iter_tool_calls(response):
            cid = str(call.get("id") or "")
            name = str(call.get("name") or "")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if name != "propose_quest":
                msg = f"未知工具 {name}"
                errors[cid] = msg
                self._record("story", name, cid, "rejected", msg, args)
                continue
            candidate = dict(args)
            if not str(candidate.get("title") or "").strip():
                msg = ("propose_quest 缺少非空 title；必须提交一个对象参数，"
                       "包含 title/summary/objective/stakes/hint/refs")
                errors[cid] = msg
                self._record("story", name, cid, "rejected", msg, args)
                continue
            leak_field, leak_word = _story_english_leak(candidate)
            if leak_field:
                msg = _english_error(name, leak_field, leak_word)
                errors[cid] = msg
                self._record("story", name, cid, "rejected", msg, args)
                continue
            if not isinstance(candidate.get("refs"), list):
                candidate["refs"] = []
            if not isinstance(candidate.get("ensure_entity"), list):
                candidate["ensure_entity"] = []
            data = candidate
            self._record("story", name, cid, "ok",
                         f"{str(data.get('title') or '')[:30]} refs={len(data['refs'])}",
                         args)
        return data, errors

    # ---------------------------------------------------------- tool feedback
    @staticmethod
    def feedback_messages(messages: List[dict], response: dict,
                          errors: Dict[str, str]) -> List[dict]:
        """Build an assistant(tool_calls) + role:tool error round for one retry."""
        calls = _iter_tool_calls(response)
        if not errors:
            return list(messages)
        if not calls:
            if "__reply__" not in errors:
                return list(messages)
            out = list(messages)
            out.append({"role": "assistant", "content": _response_content(response)})
            out.append({"role": "user",
                        "content": "上面的回复被拒绝：" + errors["__reply__"]})
            return out
        out = list(messages)
        out.append({
            "role": "assistant",
            "content": _response_content(response),
            "tool_calls": [{
                "id": str(c.get("id") or f"call_{i + 1}"),
                "type": "function",
                "function": {"name": str(c.get("name") or ""),
                             "arguments": json_dumps(c.get("arguments") or {})},
            } for i, c in enumerate(calls)],
        })
        ids = set()
        for i, call in enumerate(calls):
            raw_id = str(call.get("id") or "")
            cid = raw_id or f"call_{i + 1}"
            ids.add(raw_id)
            ids.add(cid)
            msg = errors.get(raw_id) or errors.get(cid)
            out.append({"role": "tool", "tool_call_id": cid,
                        "content": ("被拒绝：" + msg) if msg else "已接受"})
        extra = [msg for key, msg in errors.items() if key not in ids and msg]
        tail = ("上面的部分工具调用被拒绝，尚未执行。请根据 role=tool 的说明修正被拒绝的调用，"
                "并重新给出完整的一轮工具调用：保留所有仍需要的已接受效果"
                "（尤其是改变世界/人物/物件状态的调用），不要因为修正一条错误就丢掉其它有效效果，"
                "也不要只留下 event 或叙述。")
        if extra:
            tail += " 另外：" + "；".join(extra)
        out.append({"role": "user", "content": tail})
        return out

    def continuation_messages(self, messages: List[dict], response: dict,
                              tool_results: Optional[Dict[str, str]] = None,
                              prompt: str = "") -> List[dict]:
        """Append an accepted assistant tool round plus an optional next ask.

        Used by the two-phase evolution fallback: the model reports first, then
        sees its own accepted tool result and is asked to inspect events and
        submit concrete state changes via ``apply_changes``.
        """
        calls = _iter_tool_calls(response)
        if not calls:
            return list(messages)
        out = list(messages)
        pairs: List[Tuple[str, str]] = []
        wire: List[dict] = []
        for i, call in enumerate(calls):
            cid = str(call.get("id") or f"call_{i + 1}")
            name = str(call.get("name") or "")
            pairs.append((cid, name))
            wire.append({
                "id": cid,
                "type": "function",
                "function": {"name": name,
                             "arguments": json_dumps(call.get("arguments") or {})},
            })
        out.append({"role": "assistant", "content": _response_content(response),
                    "tool_calls": wire})
        results = tool_results or {}
        for cid, name in pairs:
            content = results.get(cid) or f"已接受：{name} 已记录"
            out.append({"role": "tool", "tool_call_id": cid, "content": content})
        if prompt:
            out.append({"role": "user", "content": prompt})
        return out


def json_dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


def ensure_toolbox(owner, **components) -> ToolBox:
    """Lazy toolbox accessor for components that were built standalone."""
    tb = getattr(owner, "toolbox", None)
    if isinstance(tb, ToolBox):
        return tb
    tb = ToolBox(logger=getattr(owner, "logger", None), **components)
    owner.toolbox = tb
    return tb


def llm_supports_tools(llm) -> bool:
    return bool(getattr(llm, "native_tools", False)) and hasattr(llm, "chat_tools")
