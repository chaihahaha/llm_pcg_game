"""Story director + real-time NPC dialogue (both fully LLM-generated).

The narrator keeps the model's *working context* tiny by never resending the
world: it sends a world bible (fixed), a short player brief, and a digest of
recent events/dialogue.  Long-term memory lives in SQLite, not in the prompt.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from . import prompts
from .config import cfg_get
from .db import Store
from .genres import (claims_player_handover, clean_world_text, normalize_glossary,
                     strip_handover_claims)
from .llm import LLMClient, ToolsUnsupported, parse_json_loose
from .rng import hash_int
from .terrain import is_solid
from .tokens import strip_english
from .toolbox import ensure_toolbox, llm_supports_tools, tools_for_task
from .world import LOD_CHUNK, LOD_REGION, LOD_ZONE, WorldManager

_ENSURE_PLACE_ROLES = (
    "歇脚点", "落脚点", "聚集点", "据点", "营地", "哨卡", "哨所", "关卡",
    "驿站", "废墟", "遗迹", "残垣", "棚屋", "棚子", "木屋", "石屋", "房屋",
    "建筑", "地点", "场所", "设施", "藏身处",
)
_ENSURE_STRUCTURE_WORDS = (
    "木柱", "草顶", "茅草顶", "屋顶", "墙壁", "石墙", "门板", "栅栏",
    "棚子", "棚屋", "屋子", "房子", "窑洞", "帐篷", "残墙", "断壁",
    "废墟", "残垣", "石堆", "木架", "木桩", "梁柱", "瓦砾",
)
_ENSURE_PLACE_NAMES = (
    "棚", "屋", "房", "驿", "塔", "桥", "庙", "祠", "寨", "堡", "仓",
    "窑", "洞", "墓", "碑", "墙", "门", "楼", "阁", "亭", "台", "哨卡",
    "营地", "据点", "废墟", "遗迹",
)


def _ensure_entity_kind(ent: dict, name: str) -> str:
    """Classify an ensure_entity entry as a person or a world object.

    The schema only used to describe person fields, so the model kept putting
    places and buildings (e.g. a broken hunter's shed) into ensure_entity and
    the engine dutifully spawned them as NPCs that could be talked to.  Trust
    an explicit kind, but also catch obvious places written without one.
    """
    raw = str(ent.get("kind") or "").strip().lower()
    if raw in ("object", "place", "building", "structure", "item", "location"):
        return "object"
    role = str(ent.get("role") or "").strip()
    race = str(ent.get("race") or "").strip()
    personality = str(ent.get("personality") or "").strip()
    desc = " ".join(str(ent.get(k) or "") for k in ("appearance", "desc")).strip()
    looks_place = (
        any(w in role for w in _ENSURE_PLACE_ROLES)
        or (not race and any(w in desc for w in _ENSURE_STRUCTURE_WORDS))
        or (not race and not personality
            and any(w in name for w in _ENSURE_PLACE_NAMES))
    )
    if raw in ("npc", "person", "character"):
        return "object" if looks_place and not race else "npc"
    return "object" if looks_place else "npc"


def _ensure_object_kind(name: str, desc: str) -> str:
    text = f"{name} {desc}"
    if any(w in text for w in ("废墟", "残垣", "断壁", "遗迹", "残骸", "半塌",
                               "废弃", "破棚", "废棚", "旧棚")):
        return "ruin"
    if any(w in text for w in ("石堆", "岩石", "裸岩")):
        return "rock"
    if any(w in text for w in ("火堆", "篝火", "余烬")):
        return "fire"
    if any(w in text for w in ("棚", "屋", "房", "驿", "塔", "桥", "庙", "祠",
                               "寨", "堡", "仓", "窑", "墙", "门", "哨卡", "营地")):
        return "building"
    return "object"


_DIALOGUE_SUMMARY_RE = re.compile(
    r"(?:可以|愿意|会)告诉(?:旅人|玩家|对方|你)?[^。！？]{0,12}"
    r"(?:哪里|怎么|什么|方向|去处|办法)"
    r"|算是(?:给|答|交代|回复|回应)"
    r"|给了(?:个|一个)?(?:方向|提示|说法)"
)
_DIALOGUE_QUOTES = "「」『』“”\"'"


def _looks_like_third_person_dialogue_summary(text: str) -> bool:
    """True when a reply is a narrator summary instead of NPC speech.

    Live play produced replies like "他可以告诉旅人哪里可能有东西吃，算是给了
    个方向" with no actual words from the NPC and no concrete answer.  Replies
    that already contain quoted speech are left alone so action beats around
    real dialogue keep working.
    """
    raw = str(text or "").strip()
    if not raw or any(q in raw for q in _DIALOGUE_QUOTES):
        return False
    return bool(_DIALOGUE_SUMMARY_RE.search(raw))


class Narrator:
    def __init__(self, store: Store, llm: LLMClient, cfg: Dict[str, Any], wm: WorldManager,
                 logger=None, rules=None):
        self.store = store
        self.llm = llm
        self.cfg = cfg
        self.wm = wm
        self.logger = logger
        self.rules = rules
        self.world_id = wm.world_id
        self.max_turns = int(cfg_get(cfg, "context.max_dialogue_turns", 6))
        self.max_event_digest = int(cfg_get(cfg, "context.max_event_digest", 12))
        self.memory_keep = int(cfg_get(cfg, "context.npc_memory_keep", 24))
        self.toolbox = None

    def _toolbox(self):
        return ensure_toolbox(self, store=self.store, wm=self.wm, rules=self.rules,
                              actions=None, evolution=None, narrator=self)

    @staticmethod
    def _json_dict(content: Any) -> Optional[dict]:
        text = str(content or "").strip()
        if not text.startswith("{"):
            return None
        try:
            parsed = parse_json_loose(text)
        except Exception:  # noqa: BLE001
            return None
        return parsed if isinstance(parsed, dict) else None

    # ------------------------------------------------------------------ briefs
    def player_brief(self, player) -> str:
        quest = self.current_quest()
        return (f"玩家：{player.data['name']}，等级 {player.data['level']}，"
                f"HP {player.hp}/{player.data['hp_max']}，金币 {player.data['gold']}，"
                f"坐标 ({player.x},{player.y})"
                + (f"，当前任务「{quest['title']}」" if quest else "，暂无任务"))

    def place_name(self, x: int, y: int) -> str:
        chunk = self.wm.ensure_node(3, x, y)
        zone = self.wm.ensure_node(2, x, y)
        return f"{zone.get('name','')}·{chunk.get('name','')}（{x},{y}）"

    def local_rumors(self, x: int, y: int) -> str:
        events = self.store.events_for_player(self.world_id, x, y, 48, self.max_event_digest)
        return prompts.digest_events(events, self.max_event_digest)

    # ------------------------------------------------------------------ story
    def current_quest(self) -> Optional[dict]:
        return self.store.current_story(self.world_id)

    def saga(self, limit: int = 6) -> str:
        """The player's history of arcs — the anti-amnesia ledger for the story."""
        rows = self.store.story_history(self.world_id, limit=limit)
        out = []
        for s in reversed(rows):
            objective = (s.get("data") or {}).get("objective") or ""
            out.append(f"[{s['state']}] {s['title']}：{(s['summary'] or '')[:70]}"
                       + (f"（目标：{objective[:40]}）" if objective else ""))
        return "\n".join(out)

    def _node_text(self, lod: int, x: int, y: int) -> str:
        """Name + summary of the node of *lod* containing (x, y)."""
        try:
            nx, ny, _size = self.wm.bbox(lod, x, y)
        except Exception:  # noqa: BLE001
            return ""
        node = self.store.get_node(self.world_id, lod, nx, ny)
        if not node:
            return ""
        return f"「{node.get('name', '')}」：{str(node.get('summary', ''))[:150]}"

    def story_geography(self, player) -> str:
        lines = []
        for lod, label in ((LOD_REGION, "区域"), (LOD_ZONE, "子区域"), (LOD_CHUNK, "地块")):
            text = self._node_text(lod, player.x, player.y)
            if text:
                lines.append(f"{label}{text}")
        lines.append(
            f"玩家坐标 ({player.x},{player.y})；方向以地图坐标为准（x 增大为东，y 增大为南）。"
            "任务线里的地名与方位必须以上述节点名称和真实相对位置为准。"
        )
        return "\n".join(lines)

    def story_roster(self, player, context: str = "") -> str:
        """Local NPC/object/place names the story may safely reference."""
        lines = []
        nearby_names = set()
        npcs = self.store.npcs_near(self.world_id, player.x, player.y, 14, limit=12)
        if npcs:
            def _npc_status(n: dict) -> str:
                status = clean_world_text(str(n.get("status") or ""))[:36]
                if status:
                    return f"，状态：{status}"
                last = clean_world_text(str((n.get("state") or {}).get("last") or ""))[:30]
                return f"，近况：{last}" if last else ""
            lines.append("附近人物：" + "；".join(
                f"{n['name']}（{n.get('race', '')}{n.get('role', '')}）@[{n['x']},{n['y']}]"
                f"{_npc_status(n)}"
                for n in npcs))
            nearby_names = {n["name"] for n in npcs}
        # A stale node summary in geography may name someone far away whose
        # current status contradicts it (e.g. "赵残困在菜窖" while the NPC is
        # already rescued).  Surface the live status of every NPC mentioned in
        # the context so the story model resolves the conflict correctly.
        if context:
            mentioned = [n for n in self.store.list_npcs(self.world_id, alive_only=True)
                         if n["name"] not in nearby_names and n["name"] in context]
            if mentioned:
                lines.append("相关人物近况（以自己的当前状态为准，旧概要若与之矛盾不得沿用）："
                             + "；".join(
                                 f"{n['name']}（{n.get('role', '')}）@[{n['x']},{n['y']}]"
                                 f"：{clean_world_text(str(n.get('status') or ''))[:40] or '如常'}"
                                 for n in mentioned[:8]))
        objs = self.store.objects_near(self.world_id, player.x, player.y, 14, limit=16)
        if objs:
            lines.append("附近物体：" + "；".join(
                f"{o['name']}({o['kind']})@[{o['x']},{o['y']}]：{str(o.get('desc') or '')[:36]}"
                for o in objs))
        nations = self.store.list_nations(self.world_id)
        if nations:
            lines.append("国家：" + "、".join(n["name"] for n in nations[:8]))
        # nearby chunk/zone names, so a story can mention a real neighbour
        cs = max(1, int(self.wm.chunk_size))
        cx, cy = (player.x // cs) * cs, (player.y // cs) * cs
        near_nodes = self.store.nodes_in_rect(
            self.world_id, LOD_CHUNK, cx - cs, cy - cs, cx + cs * 2 - 1, cy + cs * 2 - 1)
        if near_nodes:
            lines.append("周边地块地名：" + "、".join(n["name"] for n in near_nodes[:9]))
        zug = self._node_text(LOD_ZONE, player.x, player.y)
        if zug:
            lines.append("子区域：" + zug)
        reg = self._node_text(LOD_REGION, player.x, player.y)
        if reg:
            lines.append("区域：" + reg)
        places = self._world_places()
        if places:
            lines.append("世界专名（可作 place 引用）：" + "、".join(sorted(places)[:8]))
        return "\n".join(lines)

    def _world_places(self) -> set:
        """World-level proper nouns that may legitimately be cited as places."""
        wid = self.world_id
        world = self.store.get_world(wid) or {}
        glossary = normalize_glossary((world.get("data") or {}).get("glossary"))
        return {term for term in glossary if len(term) >= 2}

    def _story_known(self) -> Dict[str, set]:
        wid = self.world_id
        npcs = {n["name"] for n in self.store.list_npcs(wid, alive_only=False)}
        nations = {n["name"] for n in self.store.list_nations(wid)}
        objects = {o["name"] for o in self.store.list_objects(wid, alive_only=False, limit=5000)}
        nodes = {r["name"] for r in self.store.conn.execute(
            "SELECT name FROM nodes WHERE world_id=? AND name<>''", (wid,)).fetchall()}
        places = self._world_places()
        return {"npc": npcs, "nation": nations, "object": objects, "node": nodes,
                "place": places}

    def _validate_story_refs(self, data: dict) -> tuple:
        """Return ``(valid_refs, ensure_entries, problems)``."""
        known = self._story_known()
        problems: List[str] = []
        if not isinstance(data, dict):
            return [], [], ["输出不是一个 JSON 对象"]
        raw_refs = data.get("refs")
        if not isinstance(raw_refs, list):
            problems.append("缺少 refs 数组（即使不引用实体也必须输出 refs: []）")
            raw_refs = []
        raw_ensure = data.get("ensure_entity", [])
        if raw_ensure is None:
            raw_ensure = []
        if not isinstance(raw_ensure, list):
            problems.append("ensure_entity 必须是数组（可为空 []）")
            raw_ensure = []
        ensure_entries: List[dict] = []
        ensure_names: set = set()
        ensure_kinds: Dict[str, str] = {}
        for ent in raw_ensure[:4]:
            if not isinstance(ent, dict):
                continue
            name = clean_world_text(ent.get("name") or "")[:20]
            if not name or name in ensure_names:
                continue
            kind = _ensure_entity_kind(ent, name)
            if kind == "npc" and name in known["npc"]:
                continue
            if kind == "object" and name in known["object"]:
                continue
            ensure_names.add(name)
            ensure_kinds[name] = kind
            ensure_entries.append({
                "kind": kind,
                "name": name,
                "race": clean_world_text(ent.get("race") or "")[:16] if kind == "npc" else "",
                "role": clean_world_text(ent.get("role") or "")[:20],
                "personality": clean_world_text(ent.get("personality") or "")[:60] if kind == "npc" else "",
                "appearance": clean_world_text(ent.get("appearance") or "")[:80] if kind == "npc" else "",
                "desc": clean_world_text(
                    ent.get("desc") or ent.get("appearance") or ent.get("role") or "")[:120],
                "dx": ent.get("dx"),
                "dy": ent.get("dy"),
            })
        ensure_npc = {n for n, k in ensure_kinds.items() if k == "npc"}
        ensure_obj = {n for n, k in ensure_kinds.items() if k == "object"}
        allowed_kinds = {"npc", "nation", "object", "place", "zone", "chunk"}
        valid_refs: List[dict] = []
        seen_refs: set = set()
        any_known = (known["npc"] | known["nation"] | known["object"]
                     | known["node"] | known["place"])
        for ref in raw_refs:
            if isinstance(ref, str):
                kind, name = "", ref.strip()
            elif isinstance(ref, dict):
                kind = str(ref.get("kind") or "").strip().lower()
                name = str(ref.get("name") or "").strip()
            else:
                continue
            if not name:
                continue
            if kind == "npc":
                if name in ensure_obj:
                    kind = "object"
                    ok = True
                else:
                    ok = name in known["npc"] or name in ensure_npc
            elif kind == "nation":
                ok = name in known["nation"]
            elif kind == "object":
                if name in ensure_npc:
                    kind = "npc"
                    ok = True
                else:
                    ok = name in known["object"] or name in ensure_obj
            elif kind == "place":
                ok = name in known["node"] or name in known["place"]
            elif kind in ("zone", "chunk"):
                ok = name in known["node"]
            else:
                ok = name in any_known or name in ensure_names
                if ok and name in ensure_kinds:
                    kind = ensure_kinds[name]
            if not ok:
                hint = "" if kind in allowed_kinds or not kind else f"，kind={kind}"
                problems.append(f"未知名「{name}」({kind or '未指定'}{hint})")
                continue
            key = (kind or "any", name)
            if key not in seen_refs:
                seen_refs.add(key)
                valid_refs.append({"kind": kind or "any", "name": name})
        return valid_refs, ensure_entries, problems

    def _materialize_story_entities(self, player, entries: List[dict]) -> List[dict]:
        """Spawn story-required NPCs or world objects on free tiles near the player."""
        created: List[dict] = []
        if not entries:
            return created
        candidates: List[tuple] = []
        for r in range(1, 4):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) == r:
                        candidates.append((dx, dy))
        for ent in entries[:2]:
            kind = ent.get("kind") or "npc"
            name = ent["name"]
            if kind == "npc":
                exists = self.store.conn.execute(
                    "SELECT 1 FROM npcs WHERE world_id=? AND name=?",
                    (self.world_id, name)).fetchone()
            else:
                exists = self.store.conn.execute(
                    "SELECT 1 FROM objects WHERE world_id=? AND name=? AND alive=1",
                    (self.world_id, name)).fetchone()
            if exists:
                continue
            ordered = list(candidates)
            try:
                req_dx, req_dy = int(ent.get("dx") or 0), int(ent.get("dy") or 0)
            except (TypeError, ValueError, OverflowError):
                req_dx, req_dy = 0, 0
            if 0 < max(abs(req_dx), abs(req_dy)) <= 3:
                ordered.insert(0, (req_dx, req_dy))
            placed = False
            for dx, dy in ordered:
                x, y = player.x + dx, player.y + dy
                tile = self.store.get_tile(self.world_id, x, y)
                if not tile or is_solid(tile.get("terrain", "")):
                    continue
                if self.store.npcs_at(self.world_id, x, y):
                    continue
                if any(o.get("solid") for o in self.store.objects_at(self.world_id, x, y)):
                    continue
                if kind != "npc" and self.store.objects_at(self.world_id, x, y):
                    continue
                tick = int(self.store.get_world_tick(self.world_id) or 0)
                if kind == "npc":
                    self.store.add_npc(
                        self.world_id, x, y, name, race=ent.get("race", ""),
                        role=ent.get("role", ""), personality=ent.get("personality", ""),
                        appearance=ent.get("appearance", ""),
                        state={"origin": "story"}, tick=tick)
                else:
                    desc = ent.get("desc") or ent.get("appearance") or ent.get("role") or ""
                    self.store.add_object(
                        self.world_id, x, y,
                        _ensure_object_kind(name, desc), name, desc,
                        solid=0, state={"origin": "story"}, tick=tick)
                created.append({"kind": "npc" if kind == "npc" else "object",
                                "name": name})
                placed = True
                break
            if not placed and self.logger:
                self.logger.warning("story ensure_entity %s 没有可用的落脚格，未物化", name)
        if created:
            self.store.commit()
        return created

    def maybe_new_story(self, player, force: bool = False) -> Optional[dict]:
        if self.current_quest() and not force:
            return None
        quest = self.current_quest()
        recent = prompts.digest_events(
            self.store.events_for_player(self.world_id, player.x, player.y, 64, self.max_event_digest),
            self.max_event_digest)
        world_events = prompts.digest_events(
            self.store.recent_events(self.world_id, lods=[0, 1], limit=self.max_event_digest),
            self.max_event_digest)
        seed = hash_int("story", self.world_id, player.x, player.y, self.store.get_world_tick(self.world_id),
                        mod=2 ** 31)
        geography = self.story_geography(player)
        roster = self.story_roster(
            player,
            context="\n".join([geography, recent, world_events,
                               quest["summary"] if quest else ""]))

        def _ask(feedback: str = "") -> dict:
            text = prompts.story_task(
                seed, self.player_brief(player), self.wm.world_bible(), recent,
                quest["summary"] if quest else "", self.saga(), world_events,
                geography=geography, roster=roster, feedback=feedback)
            msgs = prompts.build(self.wm.world_bible(), text)
            if llm_supports_tools(self.llm):
                tb = self._toolbox()
                tools = tools_for_task("story")
                try:
                    resp = self.llm.chat_tools(msgs, tools, task="story")
                    if not resp.get("tool_calls"):
                        parsed = self._json_dict(resp.get("content"))
                        return parsed if parsed is not None else tb.story_to_data(resp)[0]
                    data, errors = tb.story_to_data(resp)
                    if errors:
                        fb = tb.feedback_messages(msgs, resp, errors)
                        resp2 = self.llm.chat_tools(fb, tools, task="story")
                        if resp2.get("tool_calls"):
                            data = tb.story_to_data(resp2)[0]
                        elif str(resp2.get("content") or "").strip():
                            parsed2 = self._json_dict(resp2.get("content"))
                            data = (parsed2 if parsed2 is not None
                                    else tb.story_to_data(resp2)[0])
                    return data
                except ToolsUnsupported:
                    pass
            fb_msgs = prompts.build(self.wm.world_bible(),
                                    text + prompts.legacy_hint("story"))
            return self.llm.json(fb_msgs, task="story", default={})

        data = _ask()
        if not isinstance(data, dict):
            data = {}
        for field in ("title", "summary", "objective", "stakes", "hint"):
            data[field] = clean_world_text(data.get(field) or "").replace("玩家", "你")
        title = str(data.get("title") or "").strip()
        if not title:
            return None
        valid_refs, ensure_entries, problems = self._validate_story_refs(data)
        if problems:
            feedback = "；".join(problems[:8])
            data2 = _ask(feedback)
            if isinstance(data2, dict) and str(data2.get("title") or "").strip():
                for field in ("title", "summary", "objective", "stakes", "hint"):
                    data2[field] = clean_world_text(data2.get(field) or "").replace("玩家", "你")
                data = data2
                title = str(data.get("title") or "").strip()
            if title:
                valid_refs, ensure_entries, problems = self._validate_story_refs(data)
            else:
                return None
        created: List[dict] = []
        if problems:
            # Still invalid after one retry: never land invented names.  Keep
            # only refs that already exist in the database.
            if self.logger:
                self.logger.warning("story refs still unresolved: %s", "；".join(problems[:4]))
            if self.rules is not None and hasattr(self.rules, "record_failure"):
                try:
                    self.rules.record_failure(
                        "任务线引用未知名被忽略：" + "；".join(problems[:4]))
                except Exception:  # noqa: BLE001
                    pass
            known = self._story_known()
            valid_refs = [r for r in valid_refs
                          if not ((r.get("kind") == "npc" and r["name"] not in known["npc"])
                                  or (r.get("kind") == "object"
                                      and r["name"] not in known["object"]))]
            ensure_entries = []
        else:
            created = self._materialize_story_entities(player, ensure_entries)
            for item in created:
                if not any(r.get("kind") == item["kind"] and r.get("name") == item["name"]
                           for r in valid_refs):
                    valid_refs.append({"kind": item["kind"], "name": item["name"]})
            # ensure entities that could not find a free tile must not leave
            # dangling refs behind
            known = self._story_known()
            valid_refs = [r for r in valid_refs
                          if not ((r.get("kind") == "npc" and r["name"] not in known["npc"])
                                  or (r.get("kind") == "object"
                                      and r["name"] not in known["object"]))]
        if quest:
            self.store.resolve_story(quest["id"], "replaced")
        data_obj = {"objective": str(data.get("objective") or ""),
                    "stakes": str(data.get("stakes") or ""),
                    "hint": str(data.get("hint") or ""),
                    "refs": valid_refs}
        if created:
            data_obj["entities"] = [c["name"] for c in created]
        self.store.set_story(
            self.world_id, int(self.store.get_world_tick(self.world_id) or 0), title,
            str(data.get("summary") or ""), "active", data_obj,
        )
        self.store.add_event(self.world_id, int(self.store.get_world_tick(self.world_id) or 0), 3, None,
                             player.x, player.y, "story", "",
                             {"action": "quest_started", "quest": title}, source="engine")
        self.store.commit()
        return self.store.current_story(self.world_id)

    def complete_story(self, note: str = "", tick: Optional[int] = None,
                       x: Optional[int] = None, y: Optional[int] = None,
                       node_id: Optional[int] = None) -> str:
        """Mark the active quest done and record the milestone in history."""
        quest = self.current_quest()
        if not quest:
            return ""
        title = str(quest.get("title") or "")
        self.store.resolve_story(quest["id"], "done")
        when = int(tick) if tick is not None else int(self.store.get_world_tick(self.world_id) or 0)
        summary = f"任务「{title}」完成" + (f"：{note}" if note else "")
        self.store.add_event(self.world_id, when, 3, node_id,
                             int(x or 0), int(y or 0), "story", summary[:200])
        self.store.commit()
        return title

    # --------------------------------------------------------------- dialogue
    def npc_memory_digest(self, npc: dict, limit: int = 10) -> str:
        mem = self.store.npc_memories(npc["id"], limit=limit)
        if not mem:
            return ""
        lines = []
        for m in mem:
            text = prompts.engine_memory_to_chinese(str(m.get("text") or ""))
            about = f"（关于{m['about']}）" if m.get("about") else ""
            lines.append(f"- [{m['kind']}]{about} {text}")
        return "\n".join(lines)

    # Traits are produced by the model itself; the engine only maps them to
    # stable identifiers so the *rule* below can be enforced.  No description of
    # any condition is authored here.
    SENSORY_HINTS = {
        "blindness": ("盲", "失明", "眼瞎", "无视", "blind"),
        "deafness": ("聋", "耳背", "deaf"),
        "muteness": ("哑", "失语", "mute"),
        "lameness": ("跛", "瘸", "lame"),
        "one_eye": ("独眼", "单眼", "one-eyed"),
    }

    CONSTRAINT_RULE = ("以上是硬约束：凡与该特征冲突的感知、动作或描述都做不到；"
                       "做不到就承认，不要假装能做到。")

    def npc_constraints(self, npc: dict) -> List[str]:
        """Return the NPC's own traits plus the rule that makes them binding."""
        traits = [str(t).strip() for t in ((npc.get("state") or {}).get("traits") or []) if t]
        blob = " ".join([npc.get("name", ""), npc.get("role", ""), npc.get("personality", ""),
                         " ".join(traits)])
        tags = [key for key, hints in self.SENSORY_HINTS.items()
                if any(h in blob for h in hints)]
        if not traits and not tags:
            return []
        declared = "、".join(dict.fromkeys(traits + tags))
        return [f"traits: {declared}", self.CONSTRAINT_RULE]

    def stance_digest(self, npc: dict) -> str:
        """How this NPC feels about the player, spelled out as a constraint.

        Derived from real state (hostility, injuries, the npc->player relation
        edge and its grudge memories) rather than left for the model to guess.
        """
        from .sim import mood_label, sim_state

        sim = sim_state(npc)
        bits = []
        if npc.get("hostile"):
            bits.append("敌视（已经对你动过手）")
        rel = [r for r in self.store.relations_for(self.world_id, "npc", npc["name"], limit=6)
               if r["other_kind"] == "player"]
        if rel:
            r = rel[0]
            bits.append(f"与你的关系：{r['kind']}({r['value']})")
        grudges = [m for m in self.store.npc_memories(npc["id"], limit=8, kinds=["grudge"])]
        if grudges:
            bits.append("你记得他做过：" + "；".join(
                prompts.engine_memory_to_chinese(str(m["text"] or ""))[:40]
                for m in grudges[:2]))
        hp, hp_max = int(npc["hp"]), int(npc["hp_max"]) or 1
        if hp < hp_max:
            bits.append(f"你身上有伤（HP {hp}/{hp_max}，伤口还在疼）")
        bits.append(f"当前情绪：{mood_label(npc.get('mood')) or '平静'}")
        bits.append(f"需求：饥饿{sim['hunger']:.0f} 疲惫{sim['fatigue']:.0f} "
                    f"愤怒{sim['anger']:.0f} 士气{sim['morale']:.0f}")
        return "；".join(bits)

    def npc_history_digest(self, npc: dict, limit: int = 3) -> str:
        """What this NPC actually lived through, straight from the event log.

        Keeps dialogue tied to recorded facts, so the NPC cannot describe
        events that never happened or contradict the archive.
        """
        rows = self.store.events_mentioning(self.world_id, npc["name"], limit=limit + 4)
        lines = []
        for e in rows:
            text = (e.get("summary") or "").strip() or prompts.fact_to_chinese(e)
            if text:
                lines.append(f"[第{e['tick'] // 24 + 1}天]{text[:60]}")
        return "；".join(lines[-limit:])

    def npc_relation_digest(self, npc: dict, limit: int = 6) -> str:
        rels = self.store.relations_for(self.world_id, "npc", npc["name"], limit=limit)
        if not rels:
            return ""
        return "；".join(f"{r['kind']}({r['value']}) {r['other_name']}" for r in rels)

    def talk(self, player, npc: dict, line: str) -> Dict[str, Any]:
        hist_rows = self.store.recent_dialogue(npc["id"], self.max_turns * 2)
        history = "\n".join(
            f"{'玩家' if r['role'] == 'player' else npc['name']}：{r['content'][:120]}"
            for r in hist_rows)
        quest = self.current_quest()
        place = self.place_name(npc["x"], npc["y"])
        seed = hash_int("dlg", npc["id"], self.store.get_world_tick(self.world_id), mod=2 ** 31)
        text = prompts.dialogue_task(
            seed, npc, self.wm.world_bible(), place, self.local_rumors(npc["x"], npc["y"]),
            history, line, (f"{quest['title']}：{str(quest.get('data',{}).get('objective',''))}"
                            if quest else ""),
            memories=self.npc_memory_digest(npc),
            relations=self.npc_relation_digest(npc),
            npc_history=self.npc_history_digest(npc),
            stance=self.stance_digest(npc),
            constraints="；".join(self.npc_constraints(npc)))
        msgs = prompts.build(self.wm.world_bible(), text)
        data = None
        if llm_supports_tools(self.llm):
            tb = self._toolbox()
            tools = tools_for_task("dialogue")
            try:
                resp = self.llm.chat_tools(msgs, tools, task="dialogue")
                parsed = self._json_dict(resp.get("content")) if not resp.get("tool_calls") else None
                if parsed is not None and (
                        "reply" in parsed or "action" in parsed or "mood" in parsed):
                    data = parsed
                else:
                    data, errors = tb.dialogue_to_data(resp)
                    if not errors and not str(resp.get("content") or "").strip():
                        # The model sometimes returns only npc_reaction/remember/
                        # update_relation calls with empty prose; that used to
                        # become a bare "……" reply without any retry.
                        errors = {"__reply__": (
                            "普通回复正文为空：必须实际写出 NPC 对玩家这句话的回答，"
                            "不能只调用工具而不说话")}
                    if (not errors
                            and _looks_like_third_person_dialogue_summary(data.get("reply"))):
                        errors = {"__reply__": (
                            "回复正文写成了第三人称摘要，没有 NPC 直接说出口的台词："
                            "请用引号写出这位 NPC 亲口回答玩家的具体内容，不要用"
                            "「他可以告诉旅人……算是给了个方向」这类概述代替回答")}
                    if errors:
                        fb = tb.feedback_messages(msgs, resp, errors)
                        if "__reply__" in errors:
                            fb.append({"role": "user", "content":
                                "请在普通回复正文里用这位 NPC 的口吻直接说出具体回答"
                                "（简体中文，可用引号写台词，给出方向/地名/条件/办法等实际信息，"
                                "不要用第三人称摘要或「给了个方向」搪塞）；npc_reaction/"
                                "remember/update_relation 等工具调用可以保留，但不能代替回答。"})
                        resp2 = self.llm.chat_tools(fb, tools, task="dialogue")
                        if resp2.get("tool_calls"):
                            data = tb.dialogue_to_data(resp2)[0]
                        elif str(resp2.get("content") or "").strip():
                            parsed2 = self._json_dict(resp2.get("content"))
                            if parsed2 is not None and (
                                    "reply" in parsed2 or "action" in parsed2
                                    or "mood" in parsed2):
                                data = parsed2
                            else:
                                data = tb.dialogue_to_data(resp2)[0]
            except ToolsUnsupported:
                data = None
        if data is None:
            fb_msgs = prompts.build(self.wm.world_bible(),
                                    text + prompts.legacy_hint("dialogue"))
            data = self.llm.json(fb_msgs, task="dialogue", default={})
        if not isinstance(data, dict):
            data = {}
        reply = str(data.get("reply") or "……").strip()
        attacked = str(data.get("action") or "") == "attack"
        if attacked and npc.get("alive", 1):
            # the model chose violence: make it real, not decorative
            dmg = max(1, int(npc["atk"]) - int(player.data["def"]) + 1)
            player.damage(dmg)
            reply = reply or f"{npc['name']}不再多言，直接动了手。"
        # the world's own laws (and any patch) get the last word on speech
        if self.rules is not None:
            hooked = self.rules.call("speech", {"npc": npc["name"], "reply": reply,
                                                "mood": data.get("mood", "")}, default=None)
            if isinstance(hooked, str) and hooked:
                reply = hooked
            reply = self.rules.sanitize_speech(reply)
        reply = clean_world_text(reply, "……")
        player_name = str(player.data.get("name") or "")
        if claims_player_handover(reply, player_name):
            reply = strip_handover_claims(reply, player_name, "……")
        tick = int(self.store.get_world_tick(self.world_id) or 0)
        self.store.add_dialogue(self.world_id, npc["id"], tick, "player", line)
        self.store.add_dialogue(self.world_id, npc["id"], tick, "npc", reply)
        from .sim import normalize_mood
        canon_mood = normalize_mood(data.get("mood")) if data.get("mood") is not None else None
        if canon_mood:
            self.store.update_npc(npc["id"], mood=canon_mood, updated_tick=tick)

        # persist what this NPC now knows, and how it feels about the player
        stored_memory = False
        raw_memories = data.get("memories")
        if not isinstance(raw_memories, list):
            raw_memories = []
        for mem in raw_memories[:3]:
            if isinstance(mem, dict) and mem.get("text"):
                mem_text = clean_world_text(mem.get("text") or "")[:200]
                if not mem_text or claims_player_handover(mem_text, player_name):
                    continue
                self.store.add_memory(self.world_id, npc["id"], tick,
                                      str(mem.get("kind", "fact"))[:16],
                                      mem_text,
                                      about=clean_world_text(mem.get("about") or "")[:32])
                stored_memory = True
        if not stored_memory:
            # Never leave a conversation without a trace: models sometimes
            # answer in prose and skip the ``remember`` tool entirely.  Store
            # a deterministic first-person Chinese fact so long-term memory
            # cannot silently stay empty.
            asked = clean_world_text(str(line or ""))[:40].strip("「」『』\"' ")
            said = clean_world_text(str(reply or ""))[:60].strip("「」『』\"' ")
            mem_text = (f"对方曾问我「{asked or '一些事情'}」，"
                        f"我答道「{said or '含糊作答'}」。")
            self.store.add_memory(
                self.world_id, npc["id"], tick, "fact", mem_text[:200],
                about=clean_world_text(player.data.get("name") or "")[:32] or "旅人")
        raw_rels = data.get("relation_changes")
        if not isinstance(raw_rels, list):
            raw_rels = []
        for rel in raw_rels[:2]:
            if not isinstance(rel, dict):
                continue
            try:
                if isinstance(rel.get("value"), bool):
                    raise ValueError
                rel_value = int(rel.get("value", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                rel_value = 0
            rel_note = clean_world_text(rel.get("note") or "")[:160]
            if claims_player_handover(rel_note, player_name):
                rel_note = strip_handover_claims(rel_note, player_name, "")
            self.store.upsert_relation(
                self.world_id, "npc", npc["name"], "player", player.data["name"],
                kind=str(rel.get("kind", "中立"))[:16],
                value=max(-5, min(5, rel_value)),
                note=rel_note, tick=tick)
        self.store.prune_memories(npc["id"], keep=self.memory_keep)
        self.consolidate_memories(npc)

        action = str(data.get("action") or "none")
        created_quest = None
        if action == "quest" and not quest:
            ad = data.get("action_data")
            if not isinstance(ad, dict):
                ad = {}
            title = clean_world_text(ad.get("quest_title") or "").strip()
            if title:
                summary = clean_world_text(ad.get("quest_summary") or "")
                self.store.set_story(self.world_id, tick, title,
                                     summary, "active",
                                     {"source_npc": npc["name"], "objective": summary})
                created_quest = self.store.current_story(self.world_id)
        self.store.prune_dialogue(self.world_id)
        self.store.commit()
        return {"reply": reply, "mood": canon_mood or "", "action": action,
                "quest": created_quest}

    def consolidate_memories(self, npc: dict) -> bool:
        """Compress an NPC's overflowing memory instead of silently dropping it.

        Forgetting the oldest entries verbatim is exactly the amnesia we are
        trying to avoid, so when the ledger grows past ``memory_keep`` we ask
        the model to fold it down, keeping every grudge, promise and name.
        """
        if self.store.memory_count(npc["id"]) <= self.memory_keep:
            return False
        mem = self.store.npc_memories(npc["id"], limit=60)
        text = "\n".join(
            f"- [{m['kind']}]{'（关于' + m['about'] + '）' if m['about'] else ''} "
            f"{prompts.engine_memory_to_chinese(str(m['text'] or ''))}"
            for m in mem)
        seed = hash_int("memory", npc["id"], self.store.get_world_tick(self.world_id), mod=2 ** 31)
        msgs = prompts.build(self.wm.world_bible(),
                             prompts.memory_consolidate_task(seed, npc, text))
        data = self.llm.json(msgs, task="memory", max_tokens=700, temperature=0.4, default={})
        if not isinstance(data, dict):
            return False
        raw_memories = data.get("memories")
        if not isinstance(raw_memories, list):
            return False
        merged = []
        for m in raw_memories[:10]:
            if not isinstance(m, dict):
                continue
            mem_text = clean_world_text(m.get("text") or "")[:200]
            if mem_text:
                merged.append({"text": mem_text,
                               "about": clean_world_text(m.get("about") or "")[:32]})
        if not merged:
            return False
        tick = int(self.store.get_world_tick(self.world_id) or 0)
        # keep the newest few verbatim, replace the rest with the consolidation
        recent = self.store.npc_memories(npc["id"], limit=3)
        self.store.conn.execute("DELETE FROM npc_memory WHERE npc_id=?", (npc["id"],))
        for m in merged:
            self.store.add_memory(self.world_id, npc["id"], tick, "history",
                                  str(m["text"])[:200], about=str(m.get("about", ""))[:32])
        for m in recent:
            self.store.add_memory(self.world_id, npc["id"], m["tick"], m["kind"],
                                  m["text"], about=m["about"])
        self.store.commit()
        if self.logger:
            self.logger.info("consolidated %d memories of %s into %d",
                             len(mem), npc["name"], len(merged))
        return True

    # ------------------------------------------------------------- narration
    @staticmethod
    def _english_hits(data: Any) -> int:
        """How many English words/identifiers leaked into narrated lines."""
        lines = data.get("lines") if isinstance(data, dict) else None
        if not isinstance(lines, list):
            return 0
        hits = 0
        for line in lines:
            if isinstance(line, dict):
                hits += len(re.findall(r"[A-Za-z]{2,}", str(line.get("text", ""))))
        return hits

    @staticmethod
    def _strip_internal_ids(text: str) -> str:
        """Remove engine bookkeeping ids the narrator copied into chronicle prose.

        Engine facts used to render ``actor_id=15`` as ``编号=15``; the model
        echoed it as "编号十五，神志渐清".  The field is gone from prompts now,
        and this is the last-line cleanup for any lingering wording.
        """
        raw = str(text or "")
        if not raw or "编号" not in raw:
            return raw
        num = r"[零〇一二两三四五六七八九十百千0-9０-９]+"
        raw = re.sub(r"[，,；;]\s*编号\s*[=：:为]?\s*" + num + r"\s*的?", "，", raw)
        raw = re.sub(r"[，,；;]\s*编号\s*[=：:为]?\s*" + num, "", raw)
        raw = re.sub(r"编号\s*[=：:为]?\s*" + num + r"\s*的?", "", raw)
        raw = re.sub(r"[，,]{2,}", "，", raw)
        raw = re.sub(r"^[，,；;\s]+", "", raw).strip()
        return raw

    def _fix_chronicle_year(self, text: str) -> str:
        """Clamp hallucinated era years (e.g. "定和九年秋") to the real year.

        The narrator prompt supplies facts as "第9天08时", and the model has
        repeatedly turned the day number into an era year ("定和九年秋") even
        though the world is only days old.  During the first game year only
        ``元年`` is valid, so rewrite any numeric year after the world era.
        """
        raw = str(text or "")
        if not raw:
            return raw
        try:
            world = self.store.get_world(self.world_id) or {}
            era = str(world.get("era") or "").strip()
            tick = int(self.store.get_world_tick(self.world_id) or 0)
        except Exception:  # noqa: BLE001 - narration must not break on repair
            return raw
        if not era or tick >= 24 * 360:
            return raw
        pattern = re.compile(re.escape(era) + r"\s*([元一二三四五六七八九十百千0-9]+)\s*年")

        def _repl(match: "re.Match[str]") -> str:
            token = match.group(1)
            if token in ("元", "一"):
                return match.group(0)
            return f"{era}元年"

        return pattern.sub(_repl, raw)

    def narrate_pending(self, limit: int = 12, force: bool = False) -> int:
        """Turn engine-produced facts into prose.

        The substrate emits structured facts only (``source="engine"``,
        ``summary=""``) because the engine must not author world narrative.  The
        model writes the history text here, once per fact, and the result is
        stored so it is never re-generated.
        """
        pending = self.store.pending_events(self.world_id, limit=limit)
        if not pending:
            return 0
        tb = self._toolbox() if llm_supports_tools(self.llm) else None
        tools = tools_for_task("narrate") if tb is not None else []
        for batch in (pending[i:i + limit] for i in range(0, len(pending), limit)):
            by_id = {int(e["id"]): e for e in batch}
            seed = hash_int("narrate", self.world_id, batch[0]["id"], mod=2 ** 31)
            lines: List[dict] = []
            data: Any = None
            used_tools = False
            msgs: List[dict] = []
            if tb is not None:
                # event ids are the fact ids the model must echo back
                facts = "\n".join(f"{int(e['id'])}: {prompts.fact_to_chinese(e)}"
                                   for e in batch)
                msgs = prompts.build(self.wm.world_bible(),
                                     prompts.narrate_task(seed, self.wm.world_bible(), facts))
                try:
                    resp = self.llm.chat_tools(msgs, tools, task="narrate",
                                               max_tokens=900, temperature=0.7)
                    parsed = (self._json_dict(resp.get("content"))
                              if not resp.get("tool_calls") else None)
                    if isinstance(parsed, dict) and isinstance(parsed.get("lines"), list):
                        lines = parsed["lines"]
                        data = parsed
                    else:
                        used_tools = True
                        lines, errors = tb.narrate_to_lines(resp, list(by_id))
                        if errors and resp.get("tool_calls"):
                            fb = tb.feedback_messages(msgs, resp, errors)
                            resp2 = self.llm.chat_tools(fb, tools, task="narrate",
                                                       max_tokens=900, temperature=0.6)
                            lines2, _ = tb.narrate_to_lines(resp2, list(by_id))
                            # Keep valid lines from the first answer; the retry
                            # only fills/replaces specific fact ids.  An empty
                            # or failed retry must not discard good narration.
                            if lines2:
                                merged = {int(x["i"]): x for x in lines}
                                for x in lines2:
                                    merged[int(x["i"])] = x
                                lines = list(merged.values())
                        data = {"lines": lines}
                except ToolsUnsupported:
                    tb = None
                    data = None
            if data is None:
                # legacy JSON fallback: facts are numbered 0..n-1
                facts = "\n".join(f"{i}: {prompts.fact_to_chinese(e)}"
                                   for i, e in enumerate(batch))
                msgs = prompts.build(
                    self.wm.world_bible(),
                    prompts.narrate_task(seed, self.wm.world_bible(), facts)
                    + prompts.legacy_hint("narrate"))
                data = self.llm.json(msgs, task="narrate", max_tokens=900, temperature=0.7,
                                     default={})
                lines = data.get("lines") if isinstance(data, dict) else []
                used_tools = False
            if not isinstance(lines, list):
                lines = []
            if self._english_hits({"lines": lines}) > 0:
                # one retry with an explicit Chinese-only reminder; keep whichever
                # answer has fewer English tokens (but never trade prose for empty)
                retry_msgs = list(msgs) + [
                    {"role": "assistant",
                     "content": json.dumps({"lines": lines}, ensure_ascii=False)},
                    {"role": "user",
                     "content": "上一条回答里混入了英文单词或英文标识符。请只使用简体中文重写全部 lines，"
                                "保留 fact_id 编号，每条 20-50 字，不得出现任何英文字母。"},
                ]
                if used_tools and tb is not None:
                    try:
                        retry_resp = self.llm.chat_tools(retry_msgs, tools, task="narrate_zh",
                                                         max_tokens=900, temperature=0.5)
                        retry_lines, _ = tb.narrate_to_lines(retry_resp, list(by_id))
                        if (retry_lines
                                and self._english_hits({"lines": retry_lines})
                                < self._english_hits({"lines": lines})):
                            lines = retry_lines
                            data = {"lines": lines}
                    except ToolsUnsupported:
                        pass
                else:
                    retry = self.llm.json(retry_msgs, task="narrate_zh", max_tokens=900,
                                          temperature=0.5, default={})
                    if (isinstance(retry, dict) and isinstance(retry.get("lines"), list)
                            and retry["lines"]
                            and self._english_hits(retry) < self._english_hits({"lines": lines})):
                        data = retry
                        lines = retry["lines"]
            written = 0
            for line in lines:
                if not isinstance(line, dict):
                    continue
                try:
                    idx = int(line.get("i"))
                except (TypeError, ValueError, OverflowError):
                    continue
                text = strip_english(str(line.get("text", ""))).strip()
                if not text:
                    continue
                text = self._strip_internal_ids(text)
                text = self._fix_chronicle_year(text)
                if used_tools:
                    ev = by_id.get(idx)
                    if ev is not None:
                        self.store.set_event_summary(int(ev["id"]), text)
                        written += 1
                elif 0 <= idx < len(batch):
                    self.store.set_event_summary(int(batch[idx]["id"]), text)
                    written += 1
            self.store.commit()
            if written == 0:
                break
        return len(pending)

    # ---------------------------------------------------------------- flavour
    def combat_flavor(self, attacker: str, defender: str, result: str, place: str) -> str:
        seed = hash_int("flavor", attacker, defender, self.store.get_world_tick(self.world_id), mod=2 ** 31)
        text = prompts.flavor_task(seed, attacker, defender, result, place)
        msgs = prompts.build(self.wm.world_bible(), text)
        data = self.llm.json(msgs, task="flavor", default={})
        if not isinstance(data, dict):
            return ""
        return clean_world_text(data.get("text") or "").strip()
