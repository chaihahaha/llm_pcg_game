"""OpenAI-compatible LLM client.

Design notes
------------
* No third-party deps — stdlib ``urllib`` only, so the game runs anywhere.
* Every call is keyed and cached in the SQLite ``llm_cache`` table.  Re-running
  the same world costs zero LLM calls, and a slow local model (the test server
  runs ~14 tok/s) is only ever asked once per unique prompt.
* A deterministic ``MockBackend`` mirrors every task so the game is fully
  playable and unit-testable with no server at all.
* Message layout is frozen-prefix friendly (stable system prompt first, then a
  per-world "bible", then the dynamic task) so llama.cpp prompt caching kicks in.
"""
from __future__ import annotations

import hashlib
import json
import re
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .config import cfg_get
from .genres import get_genre
from .rng import hash_int, pick
from .tokens import estimate_messages, estimate_tokens, sanitize_text

try:  # optional, only for nicer logs
    from . import __version__  # noqa: F401
except Exception:  # pragma: no cover
    pass


class LLMError(RuntimeError):
    pass


class ToolsUnsupported(LLMError):
    """The backend cannot handle native tool calling; callers fall back to JSON."""


class ChatResponse:
    """Normalized chat completion.

    Backends historically returned ``(content, finish_reason)`` and existing
    tests/callers still unpack two values.  ``__iter__`` keeps that contract
    alive while exposing parsed ``tool_calls`` to new callers.
    """

    __slots__ = ("content", "tool_calls", "finish_reason")

    def __init__(self, content: str = "", tool_calls: Optional[List[dict]] = None,
                 finish_reason: str = ""):
        self.content = content or ""
        self.tool_calls = list(tool_calls or [])
        self.finish_reason = str(finish_reason or "")

    def __iter__(self):
        yield self.content
        yield self.finish_reason

    def as_dict(self) -> Dict[str, Any]:
        return {"content": self.content, "tool_calls": self.tool_calls,
                "finish_reason": self.finish_reason}



def _clean_json_obj(value: Any) -> Any:
    """Recursively make strings UTF-8-safe (strip lone surrogates/junk)."""
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [_clean_json_obj(v) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = sanitize_text(k) if isinstance(k, str) else k
            out[key] = _clean_json_obj(v)
        return out
    return value


def _parse_tool_calls(raw_calls: Any) -> List[dict]:
    """Normalize OpenAI ``tool_calls`` entries into plain dicts."""
    out: List[dict] = []
    if not isinstance(raw_calls, list):
        return out
    raw_calls = _clean_json_obj(raw_calls)
    for i, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", tc.get("arguments"))
        args: Any = {}
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            text = raw_args.strip()
            if text:
                try:
                    parsed = json.loads(text)
                except ValueError:
                    parsed = parse_json_loose(text)
                if isinstance(parsed, dict):
                    args = parsed
                elif parsed is not None:
                    args = {"value": parsed}
                else:
                    args = {"_raw": text[:500]}
        if not isinstance(args, dict):
            args = {}
        out.append({
            "id": str(tc.get("id") or f"call_{i + 1}"),
            "name": name,
            "arguments": args,
        })
    return out


# --------------------------------------------------------------------------- json repair

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def _clean_keys(obj: Any) -> Any:
    """Strip whitespace that models sometimes emit inside JSON object keys.

    Observed in the wild: ``{"  name": "酸雾沉溺巷"}``.  Keys are the one place
    whitespace is never meaningful, so normalising here fixes every consumer at
    once instead of patching each field lookup.
    """
    if isinstance(obj, dict):
        return {str(k).strip(): _clean_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_keys(v) for v in obj]
    return obj


def parse_json_loose(text: str) -> Any:
    """Best-effort JSON extraction from an LLM response.

    Handles: code fences, leading/trailing prose, trailing commas, and the
    common ``{'a': 1}`` single-quote style.
    """
    if text is None:
        return None
    raw = text.strip()
    if not raw:
        return None
    m = _FENCE.search(raw)
    if m:
        raw = m.group(1).strip()

    candidates = [raw]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start != -1 and end > start:
            candidates.append(raw[start:end + 1])

    for cand in candidates:
        for attempt in (cand,
                        re.sub(r",\s*([}\]])", r"\1", cand),
                        re.sub(r",\s*([}\]])", r"\1", cand).replace("'", '"')):
            try:
                return _clean_keys(json.loads(attempt))
            except (ValueError, TypeError):
                continue
    return None


# --------------------------------------------------------------------------- transport

class _HTTPBackend:
    def __init__(self, cfg: Dict[str, Any]):
        self.base_url = str(cfg_get(cfg, "llm.base_url", "http://127.0.0.1:8080")).rstrip("/")
        self.model = cfg_get(cfg, "llm.model", "local")
        self.api_key = cfg_get(cfg, "llm.api_key", "sk-local")
        self.timeout = int(cfg_get(cfg, "llm.timeout", 300))
        self.enable_thinking = bool(cfg_get(cfg, "llm.enable_thinking", False))

    def chat(self, messages: List[dict], max_tokens: int, temperature: float,
             json_mode: bool, tools: Optional[List[dict]] = None,
             tool_choice: Optional[Any] = None) -> ChatResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        # JSON mode constrains the whole message to an object; when tools are
        # attached the narrative lives in free-text ``content`` plus structured
        # tool calls, so the two modes are mutually exclusive.
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        payload = _clean_json_obj(payload)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            # 'replace' so one bad byte in a response cannot kill the turn
            body = json.loads(resp.read().decode("utf-8", "replace"))
        choices = body.get("choices") or []
        if not choices:
            raise LLMError(f"empty choices: {str(body)[:300]}")
        choice = choices[0]
        msg = choice.get("message") or {}
        tool_calls = _parse_tool_calls(msg.get("tool_calls"))
        legacy = msg.get("function_call")
        if not tool_calls and isinstance(legacy, dict):
            tool_calls = _parse_tool_calls([{"id": "call_1", "function": legacy}])
        content = sanitize_text(str(msg.get("content") or ""))
        if not content.strip() and not tool_calls and msg.get("reasoning_content"):
            content = sanitize_text(str(msg["reasoning_content"]))
        finish = str(choice.get("finish_reason") or "")
        if tool_calls and not finish:
            finish = "tool_calls"
        return ChatResponse(content, tool_calls, finish)

    def ping(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/v1/models",
                                         headers={"Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False


# --------------------------------------------------------------------------- mock

_TERRAINS = ["grass", "tall_grass", "forest", "hill", "mountain", "water", "sand",
             "swamp", "farm", "road", "ruins", "arcane", "snow", "lava"]
_MOCK_RACES = ["人族", "精灵", "矮人", "兽人", "龙裔", "灰烬族", "海民", "沙隐族"]
_MOCK_ROLES = ["铁匠", "游侠", "学者", "祭司", "商贩", "卫兵", "草药师", "吟游诗人"]
_MOCK_SURNAME = ["", "·银叶", "·铁须", "·砂歌", "·星语", "·潮生"]
_MOCK_GIVEN = ["阿岚", "卡尔", "薇拉", "拓海", "砾岩", "暮鸦", "潮音", "灰烬", "绿霭", "白岩"]


class MockBackend:
    """Deterministic stand-in for the LLM.  Never touches the network."""

    def chat(self, messages: List[dict], max_tokens: int, temperature: float,
             json_mode: bool, tools: Optional[List[dict]] = None,
             tool_choice: Optional[Any] = None) -> ChatResponse:
        task = self._task(messages)
        seed = self._seed(messages)
        if tools:
            content, calls = self._gen_tools(task, messages, seed, tools)
            finish = "tool_calls" if calls else "stop"
            return ChatResponse(content, calls, finish)
        return ChatResponse(json.dumps(self._gen(task, messages, seed), ensure_ascii=False),
                            [], "stop")

    def ping(self) -> bool:
        return True

    @staticmethod
    def _tool_names(tools: List[dict]) -> set:
        names = set()
        for item in tools or []:
            fn = item.get("function") if isinstance(item, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                names.add(str(fn["name"]))
        return names

    def _gen_tools(self, task: str, messages: List[dict], seed: int,
                   tools: List[dict]) -> tuple[str, List[dict]]:
        """Mirror the JSON fixtures as native tool calls.

        The JSON generator stays the single source of truth, so old/new paths
        can be compared for isomorphism (F-44).
        """
        data = self._gen(task, messages, seed)
        available = self._tool_names(tools)
        calls: List[dict] = []

        def add(name: str, args: dict) -> None:
            if name in available:
                calls.append({"id": f"call_{len(calls) + 1}", "name": name,
                              "arguments": args})

        if not isinstance(data, dict):
            return json.dumps(data, ensure_ascii=False), []
        if task == "action":
            content = str(data.get("narrative") or "")
            if not data.get("feasible", True):
                return content, []
            for eff in data.get("effects") or []:
                if not isinstance(eff, dict):
                    continue
                op = str(eff.get("op") or "").strip()
                args = {k: v for k, v in eff.items() if k != "op"}
                if op in ("set_tile", "create_object", "destroy_object", "update_object",
                          "move_object", "create_npc", "move_player", "set_npc"):
                    add(op, args)
                elif op in ("grant", "event", "set_weather", "damage_player",
                            "heal_player", "damage_npc", "heal_npc", "memory", "relation"):
                    add("world_misc", {"op": op, **args})
            patch = data.get("patch")
            if isinstance(patch, dict) and patch:
                kind = str(patch.get("kind") or "").strip()
                reason = str(patch.get("reason") or "")
                if kind == "rule":
                    val = patch.get("value")
                    if isinstance(val, list):
                        val = ",".join(str(x) for x in val)
                    elif not isinstance(val, str):
                        val = str(val)
                    add("apply_rule", {"key": str(patch.get("key") or ""),
                                       "value": val, "reason": reason})
                elif kind == "code":
                    add("apply_code", {"source": str(patch.get("source") or ""),
                                       "reason": reason})
                elif kind == "hook":
                    expr = str(patch.get("expr") or "").strip()
                    hook = str(patch.get("hook") or "")
                    fn_src = expr if expr.startswith("lambda") else f"lambda ctx: ({expr})"
                    add("apply_code", {"source": f'api["add_hook"]("{hook}", {fn_src})',
                                       "reason": reason})
                elif kind == "simrule":
                    add("define_rule", {
                        "name": str(patch.get("name") or ""),
                        "trigger": str(patch.get("trigger") or ""),
                        "description": str(patch.get("description") or ""),
                        "code": str(patch.get("source") or ""),
                        "reason": reason,
                    })
                elif kind == "remove_simrule":
                    add("remove_rule", {"name": str(patch.get("name") or ""),
                                        "reason": reason})
            if data.get("cost_hours") is not None:
                add("set_cost_hours", {"cost_hours": data.get("cost_hours")})
            new_action = data.get("new_action")
            if isinstance(new_action, dict) and new_action.get("name"):
                args = {k: new_action.get(k) for k in
                        ("name", "title", "description", "cost_hours")
                        if new_action.get(k) is not None}
                add("register_action", args)
            return content, calls

        if task.startswith("evolve_"):
            report = {
                "summary": str(data.get("summary") or ""),
                "history": str(data.get("history") or ""),
                "weather": str(data.get("weather") or ""),
                "events": data.get("events") or [],
            }
            if data.get("era"):
                report["era"] = str(data.get("era") or "")
            add("report_evolution", report)
            changes = data.get("changes") or []
            if changes:
                add("apply_changes", {"changes": changes})
            return "", calls

        if task == "dialogue":
            content = str(data.get("reply") or "")
            add("npc_reaction", {"mood": str(data.get("mood") or ""),
                                 "action": str(data.get("action") or "none")})
            for mem in data.get("memories") or []:
                if isinstance(mem, dict) and mem.get("text"):
                    add("remember", {
                        "kind": str(mem.get("kind") or "fact"),
                        "about": str(mem.get("about") or ""),
                        "text": str(mem.get("text") or ""),
                    })
            for rel in data.get("relation_changes") or []:
                if isinstance(rel, dict):
                    add("update_relation", {
                        "kind": str(rel.get("kind") or "中立"),
                        "value": int(rel.get("value") or 0),
                        "note": str(rel.get("note") or ""),
                    })
            if str(data.get("action") or "") == "quest":
                ad = data.get("action_data") or {}
                title = str(ad.get("quest_title") or "").strip()
                if title:
                    add("update_quest", {"title": title,
                                         "summary": str(ad.get("quest_summary") or "")})
            return content, calls

        if task == "narrate":
            for line in data.get("lines") or []:
                if isinstance(line, dict):
                    add("narrate_fact", {"fact_id": line.get("i"),
                                         "text": str(line.get("text") or "")})
            return "", calls

        if task == "story":
            add("propose_quest", {
                "title": str(data.get("title") or ""),
                "summary": str(data.get("summary") or ""),
                "objective": str(data.get("objective") or ""),
                "stakes": str(data.get("stakes") or ""),
                "hint": str(data.get("hint") or ""),
                "refs": data.get("refs") if isinstance(data.get("refs"), list) else [],
                "ensure_entity": data.get("ensure_entity")
                if isinstance(data.get("ensure_entity"), list) else [],
            })
            return "", calls

        return json.dumps(data, ensure_ascii=False), calls

    # -- helpers
    @staticmethod
    def _text(messages: List[dict]) -> str:
        return "\n".join(str(m.get("content", "")) for m in messages)

    def _task(self, messages: List[dict]) -> str:
        m = re.search(r"\[\[TASK:([a-zA-Z_]+)\]\]", self._text(messages))
        return m.group(1) if m else "generic"

    def _seed(self, messages: List[dict]) -> int:
        m = re.search(r"\[\[SEED:(-?\d+)\]\]", self._text(messages))
        return int(m.group(1)) if m else 0

    def _field(self, messages: List[dict], name: str, default: str = "") -> str:
        m = re.search(rf"\[\[{name}:(.*?)\]\]", self._text(messages))
        return m.group(1).strip() if m else default

    def _scope(self, messages: List[dict]) -> tuple[int, int, int, int]:
        """Parse the [[SCOPE:x,y,w,h]] marker so mock deltas land in world coords."""
        m = re.search(r"\[\[SCOPE:(-?\d+),(-?\d+),(\d+),(\d+)\]\]", self._text(messages))
        if not m:
            return 0, 0, 16, 16
        return tuple(int(g) for g in m.groups())  # type: ignore[return-value]

    def _npc_names(self, messages: List[dict]) -> List[str]:
        return re.findall(r"\[([^\]@,]+)@-?\d+,-?\d+,", self._text(messages))

    def _gen(self, task: str, messages: List[dict], seed: int) -> dict:
        fn = getattr(self, f"_t_{task}", None)
        if fn is None:
            return {"ok": True, "note": f"mock:{task}"}
        return fn(messages, seed)

    # -- world tree
    def _t_world(self, messages, seed) -> dict:
        """Genre-aware deterministic world fixture (F-50..F-54).

        Each preset yields a distinct tone, familiar touchstones, bounded
        concept glossary and nation names that reuse no shared root character.
        """
        genre = self._field(messages, "GENRE", "frontier")
        table = {
            "frontier": {
                "names": ["青石界", "长河原", "杨柳渡", "麦陇原"],
                "era": ["青禾纪", "麦熟纪", "铁犁纪"],
                "nations": ["北岸国", "南坡国", "西陵国"],
                "races": ["人族", "乡民", "山民"],
                "govs": ["领主制", "教会共治", "边镇议会"],
                "techs": ["铁器", "水磨", "马车"],
                "magics": ["低魔", "神迹", "草药"],
                "resources": [["小麦", "铁矿"], ["羊毛", "井盐"], ["木材", "铜矿"]],
                "premises": ["边镇连年歉收，盐价飞涨，领主与教会互相推诿。",
                             "北境三郡歉收，驿道税卡林立，商旅纷纷绕路。"],
                "tensions": ["领主加征盐税，教会与商会各怀心思。",
                             "岁贡难以为继，边镇与王都互相指责。"],
                "hooks": ["你带着一车欠税的盐路过边镇，被税吏拦下。",
                          "你受雇替领主送一封密信，收信人却已失踪。"],
                "glossary": {"老石龛": "乡里供奉的无名石龛",
                             "盐引": "官府发的食盐运销凭证"},
                "cosmology": "乡民相信天时有常，祖先葬在山岗上看着后人耕作。",
                "magic_system": "极少数神迹与草药偏方尚存，施术要付代价且无从复制。",
                "tech_baseline": "铁器、马车、水磨与夯土城墙，无火药与蒸汽。",
                "summary": "几个边镇围着商路与盐税勉强过活，普通人关心的是收成、税单和来年的集市。",
            },
            "folklore": {
                "names": ["柳溪村", "杏花寨", "青瓦乡"],
                "era": ["旧历末年", "立村百年", "谷雨年间"],
                "nations": ["河湾寨", "西岭村", "南塘乡"],
                "races": ["村民", "山民", "渔民"],
                "govs": ["宗族长老", "乡约议事", "庙祝共管"],
                "techs": ["铁农具", "纺车", "木船"],
                "magics": ["禁忌", "托梦", "风水"],
                "resources": [["稻米", "竹木"], ["茶叶", "桐油"], ["鱼虾", "莲藕"]],
                "premises": ["村里古井夜夜作响，宗族与庙祝各执一词。",
                             "连年大旱，宗祠祭田与庙会捐税闹得不可开交。"],
                "tensions": ["族长与庙祝争夺祭田收益，年轻人想外出闯荡。",
                             "旱情未解，乡约与船帮互相指责对方得罪了神灵。"],
                "hooks": ["你回乡奔丧，却发现族谱上多了一个陌生的名字。",
                          "你路过村子借宿，半夜被井里的响动惊醒。"],
                "glossary": {"井娘娘": "古井里传闻显灵的乡土神",
                             "乡约": "宗族议定并刻在祠堂的规矩"},
                "cosmology": "乡民敬奉土地与祖先，相信山川草木都有灵性与禁忌。",
                "magic_system": "托梦、禁忌与风水之说流传乡里，灵验与否全看代价与人心。",
                "tech_baseline": "铁农具、纺车、木船与油灯，以农耕手作为主。",
                "summary": "山村靠宗族与庙会维系人情，婚丧嫁娶与田产纠纷总伴着古怪传闻。",
            },
            "age_of_sail": {
                "names": ["望海港", "白帆湾", "鲸歌港"],
                "era": ["罗盘纪", "信风纪", "远航纪"],
                "nations": ["东屿邦", "西沙港", "南礁国"],
                "races": ["海民", "渔户", "船工"],
                "govs": ["总督府", "商团议会", "船主会"],
                "techs": ["帆船", "罗盘", "火绳枪"],
                "magics": ["海神禁忌", "护身符", "怪谈"],
                "resources": [["海盐", "干鱼"], ["香料", "珊瑚"], ["木材", "麻绳"]],
                "premises": ["新总督加征船税，渔民与走私客暗中结盟。",
                             "信风迟迟不至，港口粮价一日三涨，商帮开始囤货。"],
                "tensions": ["船税翻倍，商帮与走私客都在试探新总督的底线。",
                             "两艘宝船失踪，码头工会要求停航，总督却催着出海。"],
                "hooks": ["你带着一张过期船契下船，身无分文还欠着船钱。",
                          "你在港口替人看货，货主却在夜里失踪了。"],
                "glossary": {"海神契": "渔民出海前立下的禁忌契约",
                             "船引": "总督府发放的出海许可证"},
                "cosmology": "船员相信海有主人，风暴与丰收都系于出海前的祭礼与契约。",
                "magic_system": "海神禁忌与护身符在码头流传，鲜有可验证的法术。",
                "tech_baseline": "风帆木船、罗盘、火绳枪与港口工场，无蒸汽铁甲舰。",
                "summary": "港口靠航线、信风和船税运转，水手、商帮与总督府天天为钱和规矩扯皮。",
            },
            "industrial": {
                "names": ["铁炉镇", "黑砂城", "煤河镇"],
                "era": ["煤铁纪", "铁路纪", "炉火纪"],
                "nations": ["北铁国", "南煤邦", "西砂国"],
                "races": ["矿工", "农工", "炉工"],
                "govs": ["矿主议会", "工厂委员会", "镇公所"],
                "techs": ["蒸汽机", "铁路", "电报"],
                "magics": ["无", "迷信", "旧日怪谈"],
                "resources": [["煤炭", "铁矿"], ["铜锭", "焦炭"], ["棉花", "机械"]],
                "premises": ["铁路修到矿镇，矿主压低工钱，工人酝酿罢工。",
                             "煤价暴跌，矿主停发工钱，典当行却生意兴隆。"],
                "tensions": ["矿主拖欠工钱，工会与护厂队对峙。",
                             "铁路公司强征货场，镇公所两头敷衍，工人准备停工。"],
                "hooks": ["你揣着同乡的欠条来到镇上的工厂找活干。",
                          "你坐夜班火车下错站，只剩一张当票和几枚铜板。"],
                "glossary": {"炉神": "矿工下井前祭拜的炉火之神",
                             "工牌": "工厂记录的工人身份凭证"},
                "cosmology": "矿工下井前仍会拜一拜炉火，但多数人只信手里的工钱和机器。",
                "magic_system": "几乎没有魔法，只有矿工传说与旧日怪谈。",
                "tech_baseline": "蒸汽机、铁路、电报与煤铁工厂，尚无电力普及。",
                "summary": "工业城镇被汽笛、账簿与罢工搅动，普通人在工钱、工时和矿难之间讨生活。",
            },
            "eastern": {
                "names": ["青溪县", "云渡州", "清河府"],
                "era": ["承平年间", "景和年间", "丰平年间"],
                "nations": ["东川国", "西溪国", "南陵国"],
                "races": ["乡民", "山民", "水民"],
                "govs": ["州衙", "帮会共治", "县衙"],
                "techs": ["冷兵器", "马车", "楼船"],
                "magics": ["内息", "轻功", "师门绝学"],
                "resources": [["稻米", "蚕丝"], ["茶叶", "马匹"], ["铁矿", "瓷器"]],
                "premises": ["驿道连出命案，镖局与县衙互相推诿，江湖传言四起。",
                             "盐帮与县衙争夺渡口，茶马古道上的商队频频失窃。"],
                "tensions": ["镖局与县衙互相推诿，江湖各派借命案争地盘。",
                             "渡口抽成越涨越高，小商贩与帮会暗中较劲。"],
                "hooks": ["你受师门之托押送一趟镖，刚进县就遇上了命案。",
                          "你在茶棚听说书人讲起旧案，发现画影图形正是自己。"],
                "glossary": {"内息": "武人调息运气的基础法门",
                             "镖旗": "镖局行走江湖的凭证旗帜"},
                "cosmology": "百姓敬天地君亲师，江湖人有自己的一套规矩与师徒传承。",
                "magic_system": "内息与轻功靠苦练，武者仍是血肉之躯，不能飞天遁地。",
                "tech_baseline": "冷兵器与手工业，铁器、马车、楼船和驿传。",
                "summary": "州县城池与江湖门派交错，普通人靠手艺和规矩过活，命案与赋税总能掀起波澜。",
            },
            "post_ruin": {
                "names": ["旧水塔", "铁皮镇", "三号站"],
                "era": ["断供第七年", "旧历后三十年", "停水第十年"],
                "nations": ["北站邦", "南湾邦", "东岗邦"],
                "races": ["拾荒者", "水工", "机修工"],
                "govs": ["配给站", "水塔议会", "巡逻队管委"],
                "techs": ["旧机械", "简单电路", "手摇泵"],
                "magics": ["无", "机器敬畏", "旧日怪谈"],
                "resources": [["净水", "零件"], ["旧电池", "铁皮"], ["种子", "柴油"]],
                "premises": ["净水配额被巡逻队克扣，拾荒者密谋夺回水塔。",
                             "配给站宣布减半供粮，修理铺却悄悄囤起了旧零件。"],
                "tensions": ["巡逻队克扣配额，拾荒者与修理铺暗中串联。",
                             "水塔泵机又坏了，配给站与拾荒者为谁出零件争执不下。"],
                "hooks": ["你拖着一只坏掉的净水壶来到水塔下讨生活。",
                          "你在旧货摊买到一块还能用的电路板，立刻被人盯上。"],
                "glossary": {"锈神": "拾荒者敬畏的旧机器之魂",
                             "配给票": "领取净水和口粮的纸质凭证"},
                "cosmology": "人们说不清旧世界怎么塌的，只敬畏还能转动的机器和干净的水。",
                "magic_system": "几乎没有魔法，只有对旧机器的敬畏与怪谈。",
                "tech_baseline": "旧时代机械与简单电路可修补使用，无法大规模制造。",
                "summary": "聚居点围着水、电和零件过日子，普通人最怕的是配额被克扣和机器突然坏掉。",
            },
        }
        fx = table.get(genre) or table["frontier"]
        names = list(fx["nations"])
        shift = hash_int(seed, "rot", mod=len(names))
        names = names[shift:] + names[:shift]
        era = pick(fx["era"], seed, "era") or fx["era"][0]
        nations = []
        for i, nm in enumerate(names):
            nations.append({
                "name": nm,
                "race": fx["races"][i % len(fx["races"])],
                "gov": fx["govs"][i % len(fx["govs"])],
                "tech": fx["techs"][i % len(fx["techs"])],
                "magic": fx["magics"][i % len(fx["magics"])],
                "resources": list(fx["resources"][i % len(fx["resources"])]),
                "summary": f"以{pick(['农耕','矿冶','海运','手工业','集市'], seed, 'eco', i)}为生，"
                           "与邻邦既有往来也有摩擦。",
                "capital_x": 100 + i * 160,
                "capital_y": 90 + i * 140,
            })
        relations = []
        for i in range(len(nations)):
            j = (i + 1) % len(nations)
            relations.append({
                "a": nations[i]["name"], "b": nations[j]["name"],
                "kind": pick(["敌对", "盟友", "贸易", "冷战", "世仇"], seed, "rel", i),
                "value": hash_int(seed, "v", i, mod=11) - 5,
                "note": f"围绕{pick(['水源','商路','税关','地界'], seed, 'rnote', i)}的长期争执。",
            })
        glossary = fx["glossary"]
        if seed % 2:
            glossary = dict(reversed(list(glossary.items())))
        return {
            "name": pick(fx["names"], seed, "wname") or fx["names"][0],
            "era": era,
            "premise": pick(fx["premises"], seed, "premise") or fx["premises"][0],
            "glossary": glossary,
            "touchstones": list((get_genre(genre) or get_genre("frontier"))["anchors"][:3]),
            "tension": pick(fx["tensions"], seed, "tension") or fx["tensions"][0],
            "player_hook": pick(fx["hooks"], seed, "hook") or fx["hooks"][0],
            "relations": relations,
            "cosmology": fx["cosmology"],
            "magic_system": fx["magic_system"],
            "tech_baseline": fx["tech_baseline"],
            "summary": fx["summary"],
            "nations": nations,
        }

    def _t_region(self, messages, seed) -> dict:
        return {
            "name": f"{pick(['青岚','赤砂','寒霄','暮雾','碧潮','黑曜'], seed, 'rn')}之地",
            "climate": pick(["温带湿润", "干旱多风", "寒冷漫长", "季风交替"], seed, "cl"),
            "biome_mix": [["grass", 0.30], ["forest", 0.25], ["hill", 0.18],
                          ["farm", 0.12], ["water", 0.09], ["ruins", 0.06]],
            "cultures": ["以季节祭典维系秩序", "崇尚契约与记账", "口传史诗的游牧群体"],
            "nations_present": ["（自治领地）"],
            "features": [
                {"name": "断裂星核", "kind": "arcane", "desc": "半埋于地表的晶体，夜间渗出发光雾气。"},
                {"name": "旧关隘", "kind": "ruins", "desc": "被藤蔓吞没的古代通行税卡。"},
            ],
            "hazards": ["魔力风暴", "盗匪"],
            "summary": "一片被低矮丘陵与零散林地切碎的农牧混合区，遗迹散布。",
        }

    def _t_zone(self, messages, seed) -> dict:
        return {
            "name": f"{pick(['芦荡','石岬','麦野','鸦林','盐碱','雾谷'], seed, 'zn')}",
            "biome_mix": [["grass", 0.34], ["tall_grass", 0.16], ["forest", 0.18],
                          ["hill", 0.12], ["water", 0.08], ["farm", 0.07], ["ruins", 0.05]],
            "features": [
                {"name": "半塌的守望塔", "kind": "ruins", "desc": "石砌塔身只剩三层，内有旧火痕。"},
                {"name": "浅溪渡口", "kind": "water", "desc": "供旅人涉水的浅滩，卵石密布。"},
            ],
            "hazards": ["野狼群", "夜间的魔力低语"],
            "npc_seeds": [
                {"name": pick(_MOCK_GIVEN, seed, "n1"), "race": "人族", "role": "草药师",
                 "personality": "谨慎、健谈，讨厌雨"},
                {"name": pick(_MOCK_GIVEN, seed, "n2"), "race": "矮人", "role": "铁匠",
                 "personality": "暴躁但守信"},
            ],
            "summary": "缓坡草地与零散林地交错，一条浅溪穿行其间，有废弃遗迹。",
        }

    def _t_chunk(self, messages, seed) -> dict:
        from .rng import hash_int
        biome = self._field(messages, "BIOME", "grass")
        pos = self._field(messages, "POS", "0,0")
        try:
            px, py = (int(v) for v in pos.split(",", 1))
        except (TypeError, ValueError):
            px, py = 0, 0
        # Different chunks must not invent the exact same two people; the world
        # now treats one name as one identity and skips duplicates.
        nseed = hash_int(seed, "chunk-pos", px, py, mod=10 ** 9)
        return {
            "summary": "缓坡与疏林交错，可见旧石堆。",
            "weather": pick(["晴，微风", "阴，湿冷", "小雨", "薄雾", "闷热"], seed, "w"),
            "patches": [
                {"terrain": biome, "x": 0, "y": 0, "w": 16, "h": 16},
                {"terrain": "water", "x": hash_int(seed, "p1", mod=6) + 1,
                 "y": hash_int(seed, "p2", mod=6) + 1, "w": 5, "h": 3},
                {"terrain": "forest", "x": hash_int(seed, "p3", mod=8) + 4,
                 "y": hash_int(seed, "p4", mod=8) + 4, "w": 6, "h": 6},
                {"terrain": "ruins", "x": 11, "y": 2, "w": 4, "h": 4},
            ],
            "features": [
                {"x": 3 + hash_int(seed, "f1", mod=10), "y": 5, "kind": "rock",
                 "name": "裂纹巨岩", "desc": "表面有细密裂纹，敲击时发出空洞回声。"},
                {"x": 11, "y": 9, "kind": "ruin", "name": "倒伏的石碑",
                 "desc": "字迹被苔藓覆盖，依稀可辨一个古老的族徽。"},
            ],
            "npcs": [
                {"x": 6, "y": 6, "name": pick(_MOCK_GIVEN, nseed, "cn") + pick(_MOCK_SURNAME, nseed, "cs"),
                 "race": pick(_MOCK_RACES, nseed, "cr"), "role": pick(_MOCK_ROLES, nseed, "crole"),
                 "personality": "多疑，但提到古代遗迹时话会变多。",
                 "appearance": "左手戴着褪色的铜护腕，右眼有一道白色旧疤。",
                 "traits": ["独眼"]},
                {"x": 9, "y": 11, "name": pick(_MOCK_GIVEN, nseed, "cn2") + pick(_MOCK_SURNAME, nseed, "cs2"),
                 "race": pick(_MOCK_RACES, nseed, "cr2"), "role": pick(_MOCK_ROLES, nseed, "crole2"),
                 "personality": "寡言，习惯先观察再开口。",
                 "appearance": "总披着沾满灰的羊毛斗篷，右脚微跛。"},
            ],
            "relations": [
                {"a": pick(_MOCK_GIVEN, nseed, "cn") + pick(_MOCK_SURNAME, nseed, "cs"),
                 "b": pick(_MOCK_GIVEN, nseed, "cn2") + pick(_MOCK_SURNAME, nseed, "cs2"),
                 "kind": "雇主", "value": 2, "note": "一人雇另一人看守遗迹入口。"},
            ],
            "terrain_names": {"s": "锈砂垄", "m": "酸泥滩", "T": "铁叶林",
                              "~": "钝水潭", "%": "余烬渗层"},
        }

    def _t_tile(self, messages, seed) -> dict:
        terrain = self._field(messages, "TERRAIN", "grass")
        names = {"forest": "密林", "water": "浅水", "hill": "缓坡", "mountain": "裸岩",
                 "ruins": "残垣", "farm": "田垄", "road": "旧道", "swamp": "泥沼",
                 "sand": "沙地", "tall_grass": "高草", "grass": "草甸", "arcane": "魔力渗漏点"}
        label = names.get(terrain, terrain)
        return {
            "name": label,
            "desc": f"一片{label}。土壤{['干燥','微湿','松软'][hash_int(seed,'s',mod=3)]}，"
                    f"风带来淡淡的{['草腥','土腥','铁锈','花香'][hash_int(seed,'d',mod=4)]}味。",
            "detail": "细看可见零星的昆虫足迹与旧年的枯茎。",
        }

    # -- evolution
    def _t_evolve_chunk(self, messages, seed) -> dict:
        ox, oy, w, h = self._scope(messages)
        names = self._npc_names(messages)
        mx = ox + (w // 2 if w > 2 else 0)
        my = oy + (h // 2 if h > 2 else 0)
        changes: List[dict] = [
            {"type": "new_object", "x": mx, "y": my, "kind": "track", "name": "兽径泥坑",
             "desc": "新鲜翻起的泥土，边缘有蹄印。"},
        ]
        if names:
            changes.append({"type": "memory", "name": names[0], "kind": "goal",
                            "text": "我决定盯住那条新出现的兽径。"})
            changes.append({"type": "npc", "name": names[0], "mood": "警觉",
                            "status": "在兽径旁蹲守", "note": "发现新鲜蹄印后决定留下观察。"})
        if len(names) >= 2:
            changes.append({"type": "relation", "a_kind": "npc", "a_name": names[0],
                            "b_kind": "npc", "b_name": names[1], "kind": "敌对",
                            "value": -2, "note": "为争夺兽径上的猎物起了争执。"})
        return {
            "summary": "疏林边缘出现新的兽径，遗留下被翻动的土。",
            "weather": pick(["转阴", "落雨", "放晴", "起风"], seed, "w2"),
            "events": [{"kind": "wildlife", "text": "一头野猪在草甸上翻掘根部，留下泥坑。"}],
            "changes": changes,
        }

    def _t_evolve_zone(self, messages, seed) -> dict:
        return {
            "summary": "渡口的行人增多，遗迹附近出现拾荒者。",
            "events": [{"kind": "economy", "text": "商队沿浅溪渡口扎营，短暂带动了本地交换。"}],
            "changes": [],
        }

    def _t_evolve_region(self, messages, seed) -> dict:
        return {
            "summary": "区域内的铁矿开采加速，边境摩擦升温。",
            "events": [{"kind": "politics", "text": "两国就矿脉归属互相递交了措辞强硬的文书。"}],
            "changes": [{"type": "nation", "name": "", "set": {"tech": "铁器普及"}}],
        }

    def _t_evolve_world(self, messages, seed) -> dict:
        return {
            "summary": "魔力潮汐进入丰期，各地遗迹活动增强。",
            "era": "星陨纪·魔力丰期",
            "events": [{"kind": "magic", "text": "全球魔力潮汐上升，遗迹封印普遍松动。"}],
            "changes": [],
        }

    # -- narrative
    def _t_dialogue(self, messages, seed) -> dict:
        npc = self._field(messages, "NPC", "陌生人")
        return {
            "reply": f"（{npc}压低声音）你也是为那处遗迹来的？前几日夜里，塔顶有光。"
                     "别走溪北的草甸，那里有东西在翻土。",
            "mood": "警惕",
            "action": "none",
            "memories": [{"kind": "fact", "about": "守望塔",
                          "text": "夜里塔顶有光，我亲眼见过两次。"}],
            "relation_changes": [{"kind": "相识", "value": 1,
                                  "note": "这个旅人愿意听我把话说完。"}],
        }

    def _t_story(self, messages, seed) -> dict:
        return {
            "title": "塔顶的光",
            "summary": "玩家听闻半塌的守望塔在夜间发光，可能有未被记录的魔力节点。",
            "objective": "前往守望塔附近（遗迹格）勘察并在夜间观察。",
            "stakes": "若放任不管，魔力渗漏可能吸引危险生物。",
            "hint": "向附近见多识广的人打听塔的位置。",
            "refs": [],
            "ensure_entity": [],
        }

    def _t_action(self, messages, seed) -> dict:
        """Mirrors the real contract: interpret free text into an effect program."""
        text = self._text(messages)
        intent = ""
        m = re.search(r"玩家想做：(.*)", text)
        if m:
            intent = m.group(1).strip()

        if any(k in intent for k in ("挖", "地底", "洞", "竖井")):
            return {
                "feasible": True, "action": "dig_down",
                "narrative": "你用随身的镐在泥层上开出一口竖井，湿土顺着井壁滑落，冷风从深处涌上来。",
                "cost_hours": 2,
                "effects": [
                    {"op": "set_tile", "dx": 0, "dy": 0, "terrain": "cave",
                     "name": "竖井口", "desc": "你亲手挖出的竖井，井壁还带着镐痕。"},
                    {"op": "create_object", "dx": 0, "dy": 0, "kind": "ruin",
                     "name": "堆起的湿土", "desc": "从井里挖出来的泥土，堆成一圈。"},
                    {"op": "event", "kind": "discovery", "text": "玩家挖开地表，露出一条通往地底的竖井。"},
                ],
                "new_action": {
                    "name": "dig", "title": "向下挖掘", "description": "在脚下挖一口通往地底的竖井。",
                    "cost_hours": 2,
                    "effects": [
                        {"op": "set_tile", "dx": 0, "dy": 0, "terrain": "cave", "name": "竖井口",
                         "desc": "你亲手挖出的竖井。"},
                        {"op": "event", "kind": "discovery", "text": "玩家又向下挖了一段。"},
                    ],
                },
            }
        if any(k in intent for k in ("每走一步", "每一步", "走路得")):
            return {
                "feasible": True, "action": "step_gold", "cost_hours": 0,
                "narrative": ("你以指尖在空气里划出一枚细小的符文，符文化作微光落在你的鞋尖与泥土之间；"
                              "从这一刻起，这片土地上的每一次迈步都会在你的钱袋里留下一枚金币。"),
                "patch": {
                    "kind": "simrule", "name": "步步生金", "trigger": "move",
                    "description": "每成功走一步就获得1枚金币",
                    "source": ('def rule(ctx):\n'
                               '    return [{"op": "grant", "item": "金币", "qty": 1}]'),
                    "reason": "玩家希望每走一步都能得到一枚金币",
                },
            }
        if any(k in intent for k in ("砍", "伐", "劈")):
            ids = re.findall(r"#(\d+)\s*[^；]*?\(tree\)", text)
            eff = [{"op": "event", "kind": "economy", "text": "玩家砍倒了一棵树。"}]
            if ids:
                eff.insert(0, {"op": "destroy_object", "id": int(ids[0]), "desc": "断口新鲜的树桩。"})
            return {"feasible": True, "action": "chop", "narrative": "你抡起斧子，树身发出一声闷响。",
                    "cost_hours": 1, "effects": eff}
        if any(k in intent for k in ("进食", "饥饿", "挨饿", "不必再吃", "不吃")):
            return {
                "feasible": True, "action": "end_hunger",
                "narrative": "你念出古老的词句，这片土地上的活物忽然不再感到饥饿——某种更底层的秩序被改写了。",
                "cost_hours": 0, "effects": [
                    {"op": "event", "kind": "magic", "text": "一道改写生死的律令落下，饥饿从此与这片土地无关。"}],
                "patch": {"kind": "rule", "key": "hunger_rate", "value": 0,
                          "reason": "玩家以律令取消了饥饿"},
            }
        if any(k in intent for k in ("不能说话", "闭嘴", "字符", "字数", "沉默", "禁言",
                                     "所有人", "NPC", "说长", "短句", "语言")):
            return {
                "feasible": True, "action": "silence_curse",
                "narrative": "你听见空气里响起一阵干涩的低语——某种更古老的东西回应了你，此后人们的话会变短。",
                "cost_hours": 0, "effects": [
                    {"op": "event", "kind": "magic", "text": "一道古老的咒语落在所有活物身上。"}],
                "patch": {"kind": "code",
                          "source": 'api["set_rule"]("npc_speech_max_chars", 12)',
                          "reason": "古老的沉默诅咒：所有 NPC 每句话不得超过 12 字。"},
            }
        return {
            "feasible": True, "action": "search", "narrative": "你花了一点时间翻找四周，总算有了收获。",
            "cost_hours": 1,
            "effects": [{"op": "grant", "item": "碎石块", "qty": 2},
                        {"op": "event", "kind": "discovery", "text": "玩家在附近搜寻了一番。"}],
        }

    def _t_narrate(self, messages, seed) -> dict:
        """Test double: renders the given facts, invents nothing."""
        lines = []
        for idx, raw in re.findall(r"^(\d+): (.+)$", self._text(messages), re.M):
            raw = raw.strip()
            if raw.startswith("{"):
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                # The mock must not spray English field/action names into the
                # narrator path: real prompts use pure-Chinese fact lines, and
                # the English leak guard would rightly reject this every time.
                from .prompts import fact_to_chinese
                text = fact_to_chinese({"tick": 0, "data": data})[:120]
            else:
                # F-15: facts now arrive as pure-Chinese lines, not raw JSON
                text = f"编年史载：{raw}"[:120]
            lines.append({"i": int(idx), "text": text})
        return {"lines": lines}

    def _t_flavor(self, messages, seed) -> dict:
        return {"text": pick(["你的攻击擦过它的肩，溅起一线尘土。",
                              "钝响之后，它踉跄半步，獠牙上挂着草屑。",
                              "对方闷哼一声，退到了倒木后面。"], seed, "fl")}


# --------------------------------------------------------------------------- client

class LLMClient:
    def __init__(self, cfg: Dict[str, Any], store=None, logger=None):
        self.cfg = cfg
        self.store = store
        self.logger = logger
        self.mock = bool(cfg_get(cfg, "llm.mock", False))
        self.auto_fallback = bool(cfg_get(cfg, "llm.auto_fallback_mock", True))
        self.use_cache = bool(cfg_get(cfg, "llm.cache", True))
        self.default_max = int(cfg_get(cfg, "llm.max_tokens_out", 768))
        self.retries = int(cfg_get(cfg, "llm.retries", 2))
        self.degraded = False
        self.native_tools = bool(cfg_get(cfg, "llm.native_tools", True))
        self.backend_name = "mock" if self.mock else "http"
        self.backend = MockBackend() if self.mock else _HTTPBackend(cfg)
        self.stats = {"calls": 0, "cache_hits": 0, "mock_calls": 0, "errors": 0,
                      "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    # -- public
    def ping(self) -> bool:
        try:
            return bool(self.backend.ping())
        except Exception:
            return False

    def chat(self, messages: List[dict], task: str = "generic", max_tokens: Optional[int] = None,
             temperature: Optional[float] = None, json_mode: bool = True) -> str:
        max_tokens = int(max_tokens or self.default_max)
        temperature = float(self.cfg.get("llm", {}).get("temperature", 0.85) if temperature is None else temperature)

        key = self._key(messages, task, max_tokens, temperature, json_mode=json_mode)
        if self.use_cache and self.store is not None:
            hit = self.store.cache_get(key)
            if hit is not None:
                self.stats["cache_hits"] += 1
                if self.logger:
                    self.logger.info("llm✓ %s (cache hit)", task)
                return sanitize_text(hit)

        if self.logger:
            self.logger.info("llm→ %s (≈%d tok in, max %d out)", task,
                             estimate_messages(messages), max_tokens)
        started = time.perf_counter()
        resp = self._invoke(messages, max_tokens, temperature, json_mode)
        text, finish = resp.content, resp.finish_reason
        # A truncated JSON object is worse than useless: spend one more call on a
        # bigger budget, but only if it actually buys us a parseable result.
        if json_mode and finish == "length" and max_tokens < 4000:
            bigger = min(4000, max(1200, max_tokens * 3))
            if self.logger:
                self.logger.warning("llm: response truncated at %d tokens, retrying with %d",
                                    max_tokens, bigger)
            resp2 = self._invoke(messages, bigger, temperature, json_mode)
            text2 = resp2.content
            if parse_json_loose(text2) is not None:
                text, max_tokens = text2, bigger
        text = sanitize_text(str(text or ""))
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += estimate_messages(messages)
        self.stats["completion_tokens"] += estimate_tokens(text)
        if self.logger:
            self.logger.info("llm← %s in %.1fs (finish=%s, %d chars)", task,
                             time.perf_counter() - started, finish or "stop", len(text or ""))
        if self.use_cache and self.store is not None and text:
            self.store.cache_put(key, task, text)
        return text

    def chat_tools(self, messages: List[dict], tools: List[dict], task: str = "generic",
                   tool_choice: Any = "auto", max_tokens: Optional[int] = None,
                   temperature: Optional[float] = None,
                   json_mode: bool = False) -> Dict[str, Any]:
        """Native tool-calling chat.

        Returns ``{"content": str, "tool_calls": [{"id","name","arguments"}],
        "finish_reason": str}``.  Raises :class:`ToolsUnsupported` when native
        tools are disabled or the backend rejects them; callers keep the old
        JSON protocol as fallback.
        """
        if not self.native_tools or not tools:
            raise ToolsUnsupported("native tool calling disabled")
        max_tokens = int(max_tokens or self.default_max)
        temperature = float(self.cfg.get("llm", {}).get("temperature", 0.85)
                            if temperature is None else temperature)
        key = self._key(messages, task, max_tokens, temperature,
                        json_mode=json_mode, tools=tools, tool_choice=tool_choice)
        if self.use_cache and self.store is not None:
            hit = self.store.cache_get(key)
            if hit is not None:
                try:
                    data = json.loads(hit)
                    if isinstance(data, dict) and isinstance(data.get("tool_calls"), list):
                        data = _clean_json_obj(data)
                        self.stats["cache_hits"] += 1
                        self.stats["tool_calls"] += len(data.get("tool_calls") or [])
                        if self.logger:
                            self.logger.info("llm✓ %s (cache hit, tools)", task)
                        return data
                except (ValueError, TypeError):
                    pass
        if self.logger:
            self.logger.info("llm→ %s (tools=%d, ≈%d tok in, max %d out)", task,
                             len(tools), estimate_messages(messages), max_tokens)
        started = time.perf_counter()
        try:
            resp = self._invoke(messages, max_tokens, temperature, json_mode,
                                tools=tools, tool_choice=tool_choice)
        except ToolsUnsupported:
            self.native_tools = False
            if self.logger:
                self.logger.warning("llm: backend does not support tools; falling back to JSON")
            raise
        finish = resp.finish_reason
        def _tool_calls_truncated(r: ChatResponse) -> bool:
            if not r.tool_calls:
                return True
            for c in r.tool_calls:
                args = c.get("arguments") if isinstance(c, dict) else None
                if isinstance(args, dict) and "_raw" in args:
                    return True
            return False

        if finish == "length" and max_tokens < 4000 and _tool_calls_truncated(resp):
            bigger = min(4000, max(1536, max_tokens * 2))
            if self.logger:
                self.logger.warning(
                    "llm: %s truncated tool response at %d tokens, retrying with %d",
                    task, max_tokens, bigger)
            resp2 = self._invoke(messages, bigger, temperature, json_mode,
                                 tools=tools, tool_choice=tool_choice)
            def _has_valid_tools(r: ChatResponse) -> bool:
                return bool(r.tool_calls) and not _tool_calls_truncated(r)
            if _has_valid_tools(resp2):
                resp = resp2
            elif not _has_valid_tools(resp):
                # neither side produced a complete tool call: keep the longer
                # prose (the bigger budget often finishes the analysis)
                if (resp2.content.strip() and
                        len(resp2.content.strip()) >= len(resp.content.strip())):
                    resp = resp2
                elif (resp2.tool_calls and not resp.tool_calls
                      and not resp.content.strip()):
                    resp = resp2
            finish = resp.finish_reason
        result = _clean_json_obj(resp.as_dict())
        self.stats["calls"] += 1
        self.stats["tool_calls"] += len(result["tool_calls"])
        self.stats["prompt_tokens"] += estimate_messages(messages)
        self.stats["completion_tokens"] += estimate_tokens(
            result["content"] + json.dumps(result["tool_calls"], ensure_ascii=False))
        if self.logger:
            self.logger.info("llm← %s in %.1fs (finish=%s, tools=%d, %d chars)", task,
                             time.perf_counter() - started, finish or "stop",
                             len(result["tool_calls"]), len(result["content"]))
        if self.use_cache and self.store is not None and (result["content"] or result["tool_calls"]):
            self.store.cache_put(key, task, json.dumps(result, ensure_ascii=False))
        return result

    def json(self, messages: List[dict], task: str = "generic", max_tokens: Optional[int] = None,
             temperature: Optional[float] = None, default: Any = None) -> Any:
        text = self.chat(messages, task=task, max_tokens=max_tokens, temperature=temperature, json_mode=True)
        parsed = parse_json_loose(text)
        if parsed is not None:
            return parsed
        # One repair round-trip with a nudge; different cache key, lower temp.
        if self.logger:
            self.logger.warning("llm: unparseable JSON for task=%s (len=%d), retrying",
                                task, len(text or ""))
        repair = list(messages) + [{
            "role": "user",
            "content": "上一条输出无法解析为 JSON。请只输出一个合法的 JSON 对象，"
                       "不要任何解释、markdown 代码块或多余文字。",
        }]
        text2 = self.chat(repair, task=f"{task}_repair",
                          max_tokens=max(1200, int(max_tokens or self.default_max)),
                          temperature=0.3, json_mode=True)
        parsed2 = parse_json_loose(text2)
        if parsed2 is not None:
            return parsed2
        if self.logger:
            self.logger.warning("llm: repair failed for task=%s", task)
        return {} if default is None else default

    def note(self, which: str) -> None:
        self.stats[which] = self.stats.get(which, 0) + 1

    # -- internals
    def _key(self, messages, task, max_tokens, temperature, json_mode=False, tools=None,
             tool_choice=None) -> str:
        h = hashlib.sha256()
        messages = _clean_json_obj(messages)
        h.update(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        # backend identity is part of the key: a Mock response must never be
        # replayed as if it came from the real model (or vice versa).
        h.update(f"|{self.backend_name}|{self.model_name()}|{task}|"
                 f"{max_tokens}|{temperature:.3f}|json={int(bool(json_mode))}".encode("utf-8"))
        if tools:
            # tool schemas change what the model can emit; a plain-JSON reply
            # must never be served for a tool-calling request (or vice versa)
            tools_blob = json.dumps(tools, ensure_ascii=False, sort_keys=True)
            h.update(b"|tools=")
            h.update(tools_blob.encode("utf-8"))
            if tool_choice is not None:
                h.update(("|tc=" + json.dumps(tool_choice, ensure_ascii=False, sort_keys=True)).encode("utf-8"))
        return h.hexdigest()

    def model_name(self) -> str:
        return getattr(self.backend, "model", "mock")

    def _invoke(self, messages, max_tokens, temperature, json_mode,
                tools: Optional[List[dict]] = None,
                tool_choice: Optional[Any] = None) -> ChatResponse:
        last_err: Optional[Exception] = None
        budget = max_tokens
        for attempt in range(self.retries + 1):
            try:
                out = self.backend.chat(messages, budget, temperature, json_mode,
                                        tools=tools, tool_choice=tool_choice)
                if isinstance(out, ChatResponse):
                    return out
                # backwards-compatible 2-tuple backend
                return ChatResponse(out[0], [], out[1] if len(out) > 1 else "")
            except ToolsUnsupported:
                raise
            except urllib.error.HTTPError as exc:
                # The server answered, so this is a request problem.  The usual
                # cause is prompt+completion exceeding the context window, which
                # shrinking the completion budget fixes.
                last_err = exc
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:200]
                except Exception:  # pragma: no cover
                    pass
                if self.logger:
                    self.logger.error("llm HTTP %s: %s", exc.code, detail)
                if tools and exc.code in (400, 404, 422, 501):
                    low = detail.lower()
                    if any(k in low for k in ("tool", "function", "unsupported", "not support")):
                        raise ToolsUnsupported(detail or f"HTTP {exc.code}")
                if exc.code == 400 and budget > 256:
                    budget = max(256, budget // 2)
                    if self.logger:
                        self.logger.warning("retrying with max_tokens=%d", budget)
                    continue
                break
            except Exception as exc:  # noqa: BLE001 - transport agnostic
                last_err = exc
                if (self.backend_name == "http" and self.auto_fallback
                        and self._looks_like_connection_error(exc)):
                    self._switch_to_mock(str(exc))
                    try:
                        return self.backend.chat(messages, budget, temperature, json_mode,
                                                 tools=tools, tool_choice=tool_choice)
                    except Exception as exc2:  # pragma: no cover
                        last_err = exc2
                if self.logger:
                    self.logger.warning("llm attempt %d/%d failed: %s", attempt + 1, self.retries + 1, exc)
                time.sleep(min(4.0, 0.8 * (attempt + 1)))
        self.stats["errors"] += 1
        raise LLMError(f"LLM call failed after {self.retries + 1} attempts: {last_err}")

    def _switch_to_mock(self, reason: str) -> None:
        self.mock = True
        self.degraded = True
        self.backend_name = "mock"
        self.backend = MockBackend()
        if self.logger:
            self.logger.error(
                "LLM unreachable (%s) — DEGRADED: falling back to the deterministic MockBackend; "
                "content from here on is fabricated and must not be mistaken for model output",
                reason)

    @staticmethod
    def _looks_like_connection_error(exc: Exception) -> bool:
        """True only for genuine transport failures.

        ``HTTPError`` is a subclass of ``URLError`` which is a subclass of
        ``OSError``, so a naive isinstance check would treat *any* server error
        (e.g. 400 context-overflow) as "unreachable" and silently swap in the
        Mock backend — replacing real generated content with fabricated data.
        A server that answered is by definition reachable.
        """
        if isinstance(exc, urllib.error.HTTPError):
            return False
        if isinstance(exc, (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError)):
            return True
        if isinstance(exc, OSError):
            text = str(exc).lower()
            return "refused" in text or "timed out" in text or "unreachable" in text
        return False
