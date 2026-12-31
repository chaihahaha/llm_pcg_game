"""Multi-LOD evolution.

Every scope in the LOD tree evolves on its own clock:

    chunk  : every 6 game-hours   (local weather, wildlife, small changes)
    zone   : every 48 game-hours  (settlements, travellers, local politics)
    region : every 168 hours      (economy, mining, wars, migrations)
    world  : every 720 hours      (eras, magic tides, empires)

Crucially, a local evolution call is given **both** its own neighbouring
objects (from the DB) **and** a digest of the higher-LOD evolutions that
overlap it (world/region/zone events).  A world-level "magic tide rises" or a
region-level "mine output doubles" therefore shows up concretely as new
objects / NPC behaviour at the tile level.

The LLM only ever returns small structured deltas, which are whitelist-applied
to the database.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import prompts
from .config import cfg_get
from .db import Store
from .genres import (GLOSSARY_ADD_LIMIT, MAX_GLOSSARY, MAX_MEANING_CHARS, looks_like_terrain_labels,
                     normalize_glossary)
from .llm import LLMClient, ToolsUnsupported, parse_json_loose
from .rng import hash_int, hash_unit
from .sim import Simulator, mood_label, normalize_mood, sim_digest
from .terrain import is_solid, normalize, normalize_kind
from .tokens import estimate_tokens
from .toolbox import ensure_toolbox, llm_supports_tools, tools_for_task
from .world import (LOD_CHUNK, LOD_NAMES, LOD_REGION, LOD_WORLD, LOD_ZONE, _OBJ_SOLID,
                    WorldManager, _field)

_EMPTY_VALUES = {"", "无", "none", "null", "n/a", "na", "-", "未知", "未定", "不详"}

_MAX_TOKEN_TASKS = 3600


class EvolutionEngine:
    def __init__(self, store: Store, llm: LLMClient, cfg: Dict[str, Any], wm: WorldManager,
                 logger=None, rules=None):
        self.store = store
        self.llm = llm
        self.cfg = cfg
        self.wm = wm
        self.logger = logger
        self.rules = rules
        self.world_id = wm.world_id
        self.enabled = bool(cfg_get(cfg, "evolution.enabled", True))
        self.schedule = {
            LOD_CHUNK: int(cfg_get(cfg, "evolution.schedule.chunk", 6)),
            LOD_ZONE: int(cfg_get(cfg, "evolution.schedule.zone", 48)),
            LOD_REGION: int(cfg_get(cfg, "evolution.schedule.region", 168)),
            LOD_WORLD: int(cfg_get(cfg, "evolution.schedule.world", 720)),
        }
        self.max_calls = int(cfg_get(cfg, "evolution.max_llm_calls_per_wait", 4))
        self.near_radius = int(cfg_get(cfg, "evolution.neighbor_radius", 6))
        self.max_neighbors = int(cfg_get(cfg, "evolution.max_neighbors", 12))
        self.max_local_events = int(cfg_get(cfg, "evolution.max_local_events", 14))
        self.max_higher_events = int(cfg_get(cfg, "evolution.max_higher_events", 6))
        self.max_prompt_tokens = int(cfg_get(cfg, "context.max_prompt_tokens", 24000))
        self.catchup_steps = int(cfg_get(cfg, "evolution.catchup_steps", 3))
        self.max_catchup_calls = int(cfg_get(cfg, "evolution.max_catchup_calls", 8))
        self.distance_scaling = bool(cfg_get(cfg, "evolution.distance_scaling", True))
        # the deterministic substrate runs on every advance, with zero LLM calls
        self.sim = Simulator(store, wm, rules, logger) if rules is not None else None
        self._player_xy: Optional[Tuple[int, int]] = None
        self.failures: List[str] = []   # rejected deltas, surfaced via rules.describe()
        self.toolbox = None

    def _toolbox(self):
        return ensure_toolbox(self, store=self.store, wm=self.wm, rules=self.rules,
                              actions=None, evolution=self, narrator=None)

    def _fail(self, msg: str) -> None:
        """A rejected evolution delta must be auditable, never silent."""
        text = str(msg or "").strip()
        if not text:
            return
        if text not in self.failures:
            self.failures.append(text)
            del self.failures[:-20]
        if self.rules is not None:
            self.rules.record_failure(text)
        elif self.logger:
            self.logger.warning("evolution rejected: %s", text)

    # ------------------------------------------------------------------ tick
    def tick(self) -> int:
        return int(self.store.get_meta("tick", 0) or 0)

    def advance(self, hours: int, px: int, py: int, mode: str = "world",
                on_scope=None) -> List[dict]:
        """Advance world time and evolve the scopes that are due.

        ``mode="local"`` only touches the scope the player stands in (plus its
        ancestors) — used for ordinary steps, where a world-wide sweep would
        stall the game for minutes with nothing visible to show for it.
        ``mode="world"`` sweeps every generated scope, so a place the player
        left behind keeps living; overdue-by-several-periods scopes are
        summarised in one "catch-up" call instead of being replayed step by
        step.  ``on_scope`` is called before each call so the UI can say what
        the model is working on.
        """
        if hours <= 0:
            return []
        start = self.tick()
        new_tick = start + int(hours)
        self.store.set_meta("tick", new_tick)
        if not self.enabled:
            return []
        # while a turn resolves, nothing may step onto the player's cell
        self._player_xy = (px, py)
        # 1) cheap deterministic continuity: needs, thresholds, decay, spoilage
        sim_events: List[dict] = []
        if self.sim is not None:
            sim_events = self.sim.step(new_tick, int(hours), px, py)
        # 2) the LLM only gets the scopes that are actually due
        plan = self._plan(new_tick, px, py, mode=mode)
        budget = self.max_calls
        if any(steps >= self.catchup_steps for _, _, steps, _ in plan):
            budget = max(budget, self.max_catchup_calls)
        produced: List[dict] = []
        for lod, scope, steps, elapsed in plan[:budget]:
            if on_scope is not None:
                try:
                    on_scope(lod, scope, elapsed)
                except Exception:  # noqa: BLE001 - progress must never break play
                    pass
            try:
                produced.extend(self.evolve_scope(lod, scope, new_tick, px, py,
                                                  elapsed_hours=elapsed))
            except Exception as exc:  # noqa: BLE001 - never let one scope kill the tick
                if self.logger:
                    self.logger.warning("evolution failed at lod %s node %s: %s",
                                        lod, scope.get("id"), exc)
        self._npc_drift(px, py, new_tick)
        self.store.prune_events(self.world_id)
        self.store.commit()
        self._player_xy = None
        return sim_events + produced

    def _plan(self, tick: int, px: int, py: int,
              mode: str = "world") -> List[Tuple[int, dict, int, int]]:
        """(lod, node, overdue_steps, elapsed_hours) for the scopes to evolve.

        Coarsest LOD first so this advance's macro events are available to the
        finer prompts that follow.  Nearest chunks come next, so a player who
        just walked somewhere always gets that place resolved first.

        ``mode="local"`` restricts the plan to the player's own chunk and its
        ancestor chain — the cheap subset that matters while walking.
        """
        dist = lambda n: abs(n["x"] - px) + abs(n["y"] - py)  # noqa: E731
        higher: List[Tuple[int, dict, int, int]] = []
        for lod in (LOD_WORLD, LOD_REGION, LOD_ZONE):
            if mode == "local":
                node = self.wm.ensure_node(lod, px, py)
                nodes = [node] if node else []
            elif lod == LOD_WORLD:
                nodes = self.store.nodes_of_lod(self.world_id, LOD_WORLD)
            else:
                nodes = sorted(self.store.nodes_of_lod(self.world_id, lod), key=dist)
            for node in nodes:
                elapsed = tick - int(node.get("updated_tick") or 0)
                steps = elapsed // max(1, self.schedule[lod])
                if steps >= 1:
                    higher.append((lod, node, steps, elapsed))
        higher.sort(key=lambda t: (t[0], dist(t[1])))

        chunks: List[Tuple[int, dict, int, int]] = []
        if mode == "local":
            node = self.store.get_node(self.world_id, LOD_CHUNK,
                                       (px // self.wm.chunk_size) * self.wm.chunk_size,
                                       (py // self.wm.chunk_size) * self.wm.chunk_size)
            candidates = [node] if node else []
        else:
            candidates = sorted(self.store.nodes_of_lod(self.world_id, LOD_CHUNK), key=dist)
        for node in candidates:
            elapsed = tick - int(node.get("updated_tick") or 0)
            period = self._effective_period(LOD_CHUNK, dist(node))
            steps = elapsed // max(1, period)
            if steps >= 1:
                chunks.append((LOD_CHUNK, node, steps, elapsed))

        if mode == "local":
            return higher + chunks
        # A short wait should not pay for every chunk on the map.  Only when a
        # scope is genuinely behind (several periods overdue) do we spend the
        # larger catch-up budget on the rest.
        local_budget = int(cfg_get(self.cfg, "evolution.max_chunk_scopes_per_advance", 2))
        behind = any(steps >= self.catchup_steps for _, _, steps, _ in chunks)
        if not behind:
            return higher + chunks[:local_budget]
        return higher + chunks

    # ---------------------------------------------------------------- scoping
    def evolve_scope(self, lod: int, node: dict, tick: int, px: int, py: int,
                     elapsed_hours: int = 0) -> List[dict]:
        day, hour = tick // 24 + 1, tick % 24
        scope_desc = self._scope_desc(lod, node)
        local_digest = prompts.digest_events(
            self.store.recent_events(self.world_id, lods=[lod], node_ids=[node["id"]],
                                     limit=self.max_local_events), self.max_local_events)
        higher_digest = self._higher_digest(lod, node)
        neighbor_digest = self._neighbor_digest(lod, node)

        allow_tiles = lod == LOD_CHUNK
        task = f"evolve_{LOD_NAMES[lod]}"
        seed = hash_int("evolve", self.world_id, node["id"], tick, mod=2 ** 31)
        text = prompts.evolve_task(LOD_NAMES[lod], seed, scope_desc, local_digest,
                                   higher_digest, neighbor_digest, hour, day, allow_tiles,
                                   elapsed_hours=elapsed_hours,
                                   period_hours=self.schedule[lod],
                                   bbox=(node["x"], node["y"], node["w"], node["h"]),
                                   scope_history=str((node.get("data") or {}).get("history", ""))[:400])
        if self.rules is not None:
            bias = str(self.rules.get("evolution_bias", "") or "")
            hooked = self.rules.call("evolve_bias", {"lod": lod, "name": node.get("name", "")},
                                     default=None)
            bias += ("；" + hooked) if isinstance(hooked, str) and hooked else ""
            if bias:
                text += f"\n【世界法则施加的倾向】{bias[:200]}"
        text = self._fit_budget(text)
        msgs = prompts.build(self.wm.world_bible(), text)
        if llm_supports_tools(self.llm):
            tb = self._toolbox()
            tools = tools_for_task(task)
            try:
                # "required": evolution must always report something; some
                # local models otherwise answer in fenced JSON prose instead of
                # calling tools even when the schema is attached.
                resp = self.llm.chat_tools(msgs, tools, task=task, tool_choice="required")
                if not resp.get("tool_calls"):
                    content = str(resp.get("content") or "").strip()
                    parsed = None
                    if "{" in content:
                        try:
                            parsed = parse_json_loose(content)
                        except Exception:  # noqa: BLE001
                            parsed = None
                    if isinstance(parsed, dict) and isinstance(parsed.get("evolution"), dict):
                        ev = dict(parsed["evolution"])
                        ev["changes"] = parsed.get("changes") or ev.get("changes") or []
                        parsed = ev
                    data = parsed if isinstance(parsed, dict) else tb.evolve_to_data(resp)[0]
                else:
                    data, errors = tb.evolve_to_data(resp)
                    if errors:
                        fb = tb.feedback_messages(msgs, resp, errors)
                        resp2 = self.llm.chat_tools(fb, tools, task=task,
                                                    tool_choice="required")
                        if resp2.get("tool_calls") or str(resp2.get("content") or "").strip():
                            data = tb.evolve_to_data(resp2)[0]
                return self._apply(lod, node, tick, data, elapsed_hours=elapsed_hours)
            except ToolsUnsupported:
                pass
        fb_msgs = prompts.build(self.wm.world_bible(),
                                text + prompts.legacy_hint(task))
        data = self.llm.json(fb_msgs, task=task, default={})
        return self._apply(lod, node, tick, data, elapsed_hours=elapsed_hours)

    def _scope_desc(self, lod: int, node: dict) -> str:
        data = node.get("data") or {}
        bits = [f"{LOD_NAMES[lod]}「{node.get('name','')}」", f"概要：{str(node.get('summary',''))[:200]}"]
        if lod == LOD_WORLD:
            bits.append("国家：" + prompts.digest_nations(self.store.list_nations(self.world_id)))
            bits.append(f"纪元：{(self.store.get_world(self.world_id) or {}).get('era','')}")
        elif lod == LOD_REGION:
            bits.append(f"气候：{data.get('climate','')}")
            bits.append("文化：" + "、".join(data.get("cultures", [])[:3]))
            bits.append("危险：" + "、".join(data.get("hazards", [])[:3]))
        elif lod == LOD_ZONE:
            bits.append("危险：" + "、".join(data.get("hazards", [])[:3]))
            bits.append("地物：" + "、".join(f.get("name", "") for f in data.get("features", [])[:3]))
        else:
            bits.append(f"天气：{data.get('weather','')}")
            bits.append("地物：" + "、".join(f.get("name", "") for f in data.get("features", [])[:3]))
        if lod != LOD_CHUNK:
            # high-LOD deltas may only *move/add* concrete entities inside chunks
            # that actually exist; show the model exactly which boxes are legal
            chunks = self.store.nodes_in_rect(self.world_id, LOD_CHUNK,
                                              node["x"], node["y"],
                                              node["x"] + node["w"] - 1,
                                              node["y"] + node["h"] - 1)
            if chunks:
                bits.append("已生成地块（new_object/new_npc 的坐标必须落在其中）：" + "；".join(
                    f"{c['name']}[{c['x']},{c['y']}..{c['x'] + c['w'] - 1},{c['y'] + c['h'] - 1}]"
                    for c in chunks[:8]))
            else:
                bits.append("本范围内尚无已生成地块：禁止 new_object/new_npc，只写既有实体/关系/事件")
        if lod in (LOD_WORLD, LOD_REGION):
            rels = self.store.list_relations(self.world_id, kind="nation", limit=8)
            if rels:
                bits.append("国家关系：" + "；".join(
                    f"{r['a_name']}--{r['kind']}({r['value']})-->{r['b_name']}" for r in rels[:6]))
        if lod == LOD_CHUNK:
            npcs = self.store.npcs_near(self.world_id, node["x"] + 8, node["y"] + 8, 12, limit=8)
            rel_lines = []
            for n in npcs:
                for r in self.store.relations_for(self.world_id, "npc", n["name"], limit=3):
                    rel_lines.append(f"{n['name']}--{r['kind']}({r['value']})-->{r['other_name']}")
            if rel_lines:
                bits.append("人物关系：" + "；".join(rel_lines[:6]))
        stats = self.store.stats(self.world_id)
        bits.append(f"世界规模：地块{stats['tiles']}/物体{stats['objects']}/NPC{stats['npcs']}")
        return "｜".join(bits)

    def _higher_digest(self, lod: int, node: dict) -> str:
        """Digest of evolutions at LODs above this one that overlap it."""
        if lod == LOD_WORLD:
            return "（本层已是最高层级，需自行把握宏观趋势）"
        ancestors = []
        if lod == LOD_CHUNK:
            ancestors = [self.store.get_node(self.world_id, LOD_ZONE, node["x"], node["y"]),
                         self.store.get_node(self.world_id, LOD_REGION, node["x"], node["y"])]
        elif lod == LOD_ZONE:
            ancestors = [self.store.get_node(self.world_id, LOD_REGION, node["x"], node["y"])]
        node_ids = [a["id"] for a in ancestors if a]
        events = self.store.recent_events(self.world_id, lods=[LOD_REGION, LOD_WORLD, LOD_ZONE],
                                          limit=40)
        picked = []
        for ev in events:
            if ev["lod"] >= lod:
                continue
            if ev["node_id"] in node_ids or ev["lod"] == LOD_WORLD:
                if (ev.get("summary") or "").strip():
                    picked.append(ev)
        picked = picked[:self.max_higher_events]
        if not picked:
            return "（近期无更高层级的重大演化）"
        return "；".join(f"[{LOD_NAMES.get(e['lod'],'?')}] {e['summary'][:70]}" for e in picked)

    def _neighbor_digest(self, lod: int, node: dict) -> str:
        if lod == LOD_CHUNK:
            cx, cy = node["x"], node["y"]
            objs = self.store.objects_near(self.world_id, cx + 8, cy + 8, 12, self.max_neighbors,
                                           alive_only=False)
            # prefer the ones actually inside this chunk
            inside = [o for o in objs if cx <= o["x"] < cx + 16 and cy <= o["y"] < cy + 16]
            others = [o for o in objs if o not in inside]
            picks = (inside[: self.max_neighbors] + others[: max(0, self.max_neighbors - len(inside))])
            npcs = self.store.npcs_near(self.world_id, cx + 8, cy + 8, 12, limit=6)
            parts = []
            if picks:
                # destroyed things are shown as ruins so the model stops
                # re-announcing their destruction or treating them as intact.
                # Old descriptions are included as baselines: a rewrite
                # ("水面较此前降低") may only refer to something actually shown.
                def _obj_line(o: dict) -> str:
                    head = (f"{'[已毁]' if not o.get('alive') else ''}#{o['id']}"
                            f"[{o['x']},{o['y']}]{o['name']}({o['kind']})")
                    desc = str(o.get("desc") or "").strip()
                    if desc:
                        head += f"：{desc[:70]}"
                    prev = str((o.get("state") or {}).get("last_desc") or "").strip()
                    if prev and prev not in desc:
                        head += f"（旧貌：{prev[:40]}）"
                    return head
                parts.append("物体：" + "；".join(_obj_line(o) for o in picks))
            if npcs:
                parts.append("NPC：" + "；".join(self._npc_line(n) for n in npcs))
            # tiles the model previously rewrote (desc/detail) are shown as
            # baselines too, so a tile rewrite cannot invent a prior state
            tiles = [t for t in self.store.list_tiles(
                self.world_id, cx, cy, cx + 15, cy + 15)
                if str(t.get("desc") or "").strip()
                or str((t.get("data") or {}).get("detail") or "").strip()]
            if tiles:
                def _tile_line(t: dict) -> str:
                    d = str(t.get("desc") or "").strip()
                    det = str((t.get("data") or {}).get("detail") or "").strip()
                    extra = f"；细节：{det[:50]}" if det and det not in d else ""
                    return f"[{t['x']},{t['y']}]{t.get('name') or t.get('terrain')}：{d[:70] or det[:70]}{extra}"
                parts.append("有描写的格子：" + "；".join(_tile_line(t) for t in tiles[:8]))
            return "\n".join(parts)
        if lod == LOD_ZONE:
            subs = self.store.nodes_in_rect(self.world_id, LOD_CHUNK, node["x"], node["y"],
                                            node["x"] + self.wm.zone_size - 1,
                                            node["y"] + self.wm.zone_size - 1)
            return "；".join(f"{n['name']}({str(n.get('summary',''))[:40]})" for n in subs[:6])
        if lod == LOD_REGION:
            subs = self.store.nodes_in_rect(self.world_id, LOD_ZONE, node["x"], node["y"],
                                            node["x"] + self.wm.region_size - 1,
                                            node["y"] + self.wm.region_size - 1)
            return "；".join(f"{n['name']}({str(n.get('summary',''))[:40]})" for n in subs[:6])
        return prompts.digest_nations(self.store.list_nations(self.world_id))

    # ------------------------------------------------------------------ apply
    def _apply(self, lod: int, node: dict, tick: int, data: Dict[str, Any],
               elapsed_hours: int = 0) -> List[dict]:
        if not isinstance(data, dict):
            data = {}
        # refresh the occupied-cell guard so no delta can park an NPC on the
        # player, even when _apply is invoked outside a full advance()
        player_row = self.store.get_player(self.world_id)
        if player_row:
            self._player_xy = (int(player_row["x"]), int(player_row["y"]))
        created: List[dict] = []
        summary = str(data.get("summary") or "").strip()
        weather = str(data.get("weather") or "").strip()

        node_data = dict(node.get("data") or {})
        if weather and lod == LOD_CHUNK:
            node_data["weather"] = weather[:20]
        # A rolling per-scope memory.  The shared event table is truncated to a
        # window, so without this the model re-runs resolved beats ("the squad
        # withdrew" on day 5, "the squad is here" on day 9).
        history = str(_field(data, "history", "past", "chronicle", default="")).strip()
        ev_texts = [str(ev.get("text", "")).strip() for ev in (data.get("events") or [])
                    if isinstance(ev, dict) and str(ev.get("text", "")).strip()]
        if history:
            node_data["history"] = history[:400]
        elif ev_texts:
            merged = (node_data.get("history", "") + "；" + "；".join(ev_texts)).strip("；")
            node_data["history"] = merged[-400:]
        changes = data.get("changes") if isinstance(data.get("changes"), list) else []

        # one evolution step is a step: an NPC may not cross the map in it
        move_budget: Dict[int, int] = {}
        for ch in changes[:6]:
            if not isinstance(ch, dict):
                continue
            try:
                self._apply_change(lod, node, tick, ch, move_budget)
            except Exception as exc:  # noqa: BLE001
                if self.logger:
                    self.logger.debug("skip change %s: %s", ch, exc)

        # one optional new concept term per world (F-53)
        gadd = data.get("glossary_add")
        if isinstance(gadd, dict):
            self._apply_glossary_add(gadd, tick)

        # world era can be updated directly
        if lod == LOD_WORLD and data.get("era"):
            self.store.update_world(self.world_id, era=str(data["era"])[:40], updated_tick=tick)

        center_x = node["x"] + (node["w"] // 2)
        center_y = node["y"] + (node["h"] // 2)
        events = [ev for ev in (data.get("events") or [])[:4] if isinstance(ev, dict)]
        events = [ev for ev in events if str(ev.get("text") or "").strip()]
        window_start = max(0, tick - elapsed_hours) if elapsed_hours > 0 else tick
        for i, ev in enumerate(events):
            # A catch-up covers many hours: spread its events across the window
            # instead of stamping them all at the same instant, otherwise the
            # timeline reads as if everything happened simultaneously.  Clamp
            # to [window_start, tick] so a leap from a fresh world can never
            # stamp an event before day 1 / tick 0 or in the future.
            if elapsed_hours > 0 and len(events) > 1 and tick > window_start:
                span = tick - window_start
                ev_tick = window_start + int((i + 1) * span / (len(events) + 1))
                ev_tick = max(window_start, min(tick, ev_tick))
            else:
                ev_tick = tick
            text = str(ev["text"]).strip()
            kind = str(ev.get("kind") or "event")[:20]
            eid = self.store.add_event(self.world_id, ev_tick, lod, node["id"],
                                       center_x, center_y, kind, text[:200])
            created.append({"id": eid, "tick": ev_tick, "lod": lod, "kind": kind, "summary": text,
                            "x": center_x, "y": center_y, "node_id": node["id"]})

        self.store.update_node(node["id"], summary=summary or None, data=node_data, tick=tick)
        self.store.commit()
        return created

    def _apply_glossary_add(self, gadd: Dict[str, Any], tick: int) -> None:
        """Persist an approved glossary_add onto the world data (bounds re-checked)."""
        term = str(gadd.get("term") or "").strip().strip("「」『』\"'")[:16]
        meaning = str(gadd.get("meaning") or "").strip()
        if not term or not meaning or len(meaning) > MAX_MEANING_CHARS:
            return
        world = self.store.get_world(self.world_id) or {}
        wdata = dict(world.get("data") or {})
        raw = wdata.get("glossary")
        if looks_like_terrain_labels(raw):
            labels = dict(wdata.get("terrain_labels") or {})
            labels.update({str(k): str(v) for k, v in raw.items()})
            wdata["terrain_labels"] = labels
            raw = {}
        glossary = normalize_glossary(raw)
        added = list(wdata.get("glossary_added") or [])
        if len(added) >= GLOSSARY_ADD_LIMIT:
            return
        if len(glossary) >= MAX_GLOSSARY + GLOSSARY_ADD_LIMIT:
            return
        if term in glossary:
            return
        glossary[term] = meaning
        added.append(term)
        wdata["glossary"] = glossary
        wdata["glossary_added"] = added
        self.store.update_world(self.world_id, data=wdata, updated_tick=tick)
        self.store.commit()
        if self.logger:
            self.logger.info("世界专名表新增：%s=%s", term, meaning)

    MAX_MOVE_PER_CHANGE = 2
    MAX_MOVE_PER_STEP = 3

    def _materialized(self, x: int, y: int) -> bool:
        """Is the chunk containing (x, y) generated at tile level?"""
        cs = max(1, int(self.wm.chunk_size))
        return self.store.get_node(self.world_id, LOD_CHUNK,
                                   (x // cs) * cs, (y // cs) * cs) is not None

    def _apply_change(self, lod: int, node: dict, tick: int, ch: Dict[str, Any],
                      move_budget: Dict[int, int] | None = None) -> None:
        kind = str(ch.get("type") or "").strip()

        if kind == "new_object":
            x, y = int(ch.get("x", -1)), int(ch.get("y", -1))
            if not self._in_scope(node, x, y):
                self._fail(f"new_object ({x},{y}) 超出 {LOD_NAMES.get(lod, lod)} 范围，已拒绝")
                return
            if lod != LOD_CHUNK and not self._materialized(x, y):
                self._fail(f"new_object「{str(ch.get('name', ''))[:20]}」落在未生成的地块 ({x},{y})，已拒绝")
                return
            otype = normalize_kind(str(ch.get("kind", "object")))
            solid = int(_OBJ_SOLID.get(otype, 0))
            name = str(ch.get("name", ""))[:30]
            desc = str(ch.get("desc", ""))[:200]
            # If something already died on this tile, transform that row instead
            # of stacking a second entity on it — otherwise the same coordinate
            # ends up holding both "the ruins of X" and "an active Y".
            remnant = next((o for o in self.store.objects_at(self.world_id, x, y, alive_only=False)
                            if not o.get("alive")), None)
            if remnant is not None:
                state = dict(remnant.get("state") or {})
                state.pop("destroyed", None)
                state["transformed_from"] = remnant["name"]
                state["last_desc"] = remnant.get("desc", "")
                self.store.update_object(
                    remnant["id"], alive=1, name=name or remnant["name"], kind=otype,
                    desc=desc or f"{remnant['name']}变化而来。", solid=solid, hp=0,
                    state=state, updated_tick=tick)
                self.store.add_event(self.world_id, tick, lod, node["id"], x, y, "transformation",
                                     "", {"action": "transformed", "actor": remnant["name"],
                                          "actor_id": remnant["id"], "into": name or otype},
                                     source="engine")
                return
            self.store.add_object(self.world_id, x, y, otype, name, desc, solid=solid, tick=tick)

        elif kind == "new_npc":
            x, y = int(ch.get("x", -1)), int(ch.get("y", -1))
            if not self._in_scope(node, x, y):
                self._fail(f"new_npc ({x},{y}) 超出 {LOD_NAMES.get(lod, lod)} 范围，已拒绝")
                return
            if lod != LOD_CHUNK and not self._materialized(x, y):
                self._fail(f"new_npc「{str(ch.get('name', ''))[:20]}」落在未生成的地块 ({x},{y})，已拒绝")
                return
            name = str(ch.get("name", "")).strip()[:20]
            if not name or self.store.find_npc_by_name(self.world_id, name):
                return
            if self.store.count_npcs(self.world_id) >= 200:
                return
            self.store.add_npc(self.world_id, x, y, name, race=str(ch.get("race", ""))[:16],
                               role=str(ch.get("role", ""))[:20],
                               personality=str(ch.get("personality", ""))[:60],
                               state={"origin_node": node["id"]}, tick=tick)

        elif kind == "npc":
            name = str(ch.get("name", "")).strip()
            npc = self.store.find_npc_by_name(self.world_id, name) if name else None
            if not npc:
                return
            if not npc.get("alive", 1):
                return  # the dead do not evolve
            patch: Dict[str, Any] = {}
            if ch.get("hp_delta") is not None:
                hp = max(0, min(int(npc["hp_max"]), int(npc["hp"]) + int(ch["hp_delta"])))
                patch["hp"] = hp
                if hp == 0:
                    patch["alive"] = 0
            mv = ch.get("move")
            if isinstance(mv, (list, tuple)) and len(mv) == 2:
                dx, dy = int(mv[0]), int(mv[1])
                spent = (move_budget or {}).get(npc["id"], 0)
                if (abs(dx) <= self.MAX_MOVE_PER_CHANGE and abs(dy) <= self.MAX_MOVE_PER_CHANGE
                        and spent + abs(dx) + abs(dy) <= self.MAX_MOVE_PER_STEP):
                    nx, ny = int(npc["x"]) + dx, int(npc["y"]) + dy
                    if self._in_scope(node, nx, ny) and self._npc_can_enter(npc, nx, ny):
                        patch["x"], patch["y"] = nx, ny
                        if move_budget is not None:
                            move_budget[npc["id"]] = spent + abs(dx) + abs(dy)
                elif self.logger:
                    self.logger.info("rejected reposition of %s by (%d,%d) — too far for one step",
                                     npc["name"], dx, dy)
            raw_mood = str(ch.get("mood", "")).strip()
            # models occasionally emit a placeholder ("无", "none") instead of an
            # emotion, or invent labels like "wary_exhausted"; only the enum
            # (or its Chinese aliases) may be stored, otherwise keep the old one
            if raw_mood and raw_mood.lower() not in _EMPTY_VALUES:
                canon = normalize_mood(raw_mood)
                if canon:
                    patch["mood"] = canon
                else:
                    self._fail(f"人物「{npc['name']}」的心情「{raw_mood[:16]}」不在情绪表内，已忽略")
            state = dict(npc.get("state") or {})
            state_dirty = False
            if ch.get("status"):
                new_status = str(ch["status"])[:24]
                old_status = str(npc.get("status") or "")
                if new_status and new_status != old_status:
                    if old_status:
                        state["prev_status"] = old_status[:24]
                    patch["status"] = new_status
                    state_dirty = True
            note = str(ch.get("note", ""))[:80]
            if note:
                state["last"] = note
                state_dirty = True
            if state_dirty:
                patch["state"] = state
            patch["updated_tick"] = tick
            self.store.update_npc(npc["id"], **patch)

        elif kind == "object":
            oid = ch.get("id")
            if oid is None:
                return
            obj = self.store.get_object(int(oid))
            if obj is None:
                return
            if ch.get("destroyed"):
                if obj.get("alive", 1):
                    self.store.destroy_object(int(oid), tick=tick,
                                              desc=str(ch.get("desc", "") or "")[:200])
                    self.store.add_event(self.world_id, tick, lod, node["id"],
                                         obj["x"], obj["y"], "destruction", "",
                                         {"action": "destroyed", "actor": obj["name"],
                                          "actor_id": obj["id"]}, source="engine")
            else:
                patch: Dict[str, Any] = {}
                if ch.get("desc"):
                    # keep history: a new description is appended, never a rewrite
                    prev = (obj.get("state") or {}).get("last_desc") or obj.get("desc") or ""
                    patch["desc"] = (str(ch["desc"])[:200] if not prev
                                     else f"{str(ch['desc'])[:120]}（原为：{prev[:60]}）")
                if ch.get("hp") is not None:
                    patch["hp"] = max(0, min(int(obj.get("hp_max") or 0) or 10 ** 6,
                                             int(ch["hp"])))
                patch["updated_tick"] = tick
                self.store.update_object(int(oid), **patch)

        elif kind == "tile" and lod == LOD_CHUNK:
            x, y = int(ch.get("x", -1)), int(ch.get("y", -1))
            if not self._in_scope(node, x, y):
                return
            terrain = normalize(str(ch.get("terrain", ""))) if ch.get("terrain") else None
            desc = str(ch.get("desc", ""))[:200]
            tile = self.store.get_tile(self.world_id, x, y) or {}
            old_data = dict(tile.get("data") or {})
            old_desc = str(tile.get("desc") or old_data.get("detail") or "").strip()
            if desc and old_desc and "原为" not in desc:
                base_prev = old_desc.split("（原为：")[0]
                desc = f"{desc[:120]}（原为：{base_prev[:60]}）"
            # the old terrain's detail text must not survive a terrain rewrite;
            # if the model gave neither desc nor detail, keep what was there.
            raw_detail = ch.get("detail", ch.get("desc"))
            data_obj = dict(tile.get("data") or {})
            if raw_detail is not None:
                detail = str(raw_detail)[:200]
                if detail:
                    data_obj["detail"] = detail
                else:
                    data_obj.pop("detail", None)
            self.store.update_tile_fields(self.world_id, x, y,
                                          terrain=terrain,
                                          desc=desc or None,
                                          data=data_obj,
                                          updated_tick=tick)

        elif kind == "relation":
            a_kind = str(ch.get("a_kind", "")).strip().lower()
            b_kind = str(ch.get("b_kind", "")).strip().lower()
            a_name = str(ch.get("a_name", "")).strip()[:32]
            b_name = str(ch.get("b_name", "")).strip()[:32]
            if a_kind not in ("nation", "npc") or b_kind not in ("nation", "npc"):
                self._fail(f"关系端点类型必须是 npc 或 nation（收到 {a_kind or '？'}/{b_kind or '？'}），已拒绝")
                return
            if not self._entity_exists(a_kind, a_name) or not self._entity_exists(b_kind, b_name):
                self._fail(f"关系 {a_name or '？'}→{b_name or '？'} 被拒：一方并不存在")
                return
            self.store.upsert_relation(
                self.world_id, a_kind, a_name, b_kind, b_name,
                kind=str(ch.get("kind", "中立"))[:16],
                value=int(ch.get("value", 0) or 0),
                note=str(ch.get("note", ""))[:160], tick=tick,
            )

        elif kind == "memory":
            name = str(ch.get("name", "")).strip()
            npc = self._npc_any(name) if name else None
            if not npc:
                self._fail(f"记忆被拒：人物「{name or '（空）'}」并不存在")
                return
            about = str(ch.get("about", "")).strip()[:32]
            if about and not self._about_exists(about):
                self._fail(f"记忆被拒：涉及的人或地「{about}」并不存在")
                return
            self.store.add_memory(self.world_id, npc["id"], tick,
                                  str(ch.get("kind", "fact"))[:16],
                                  str(ch.get("text", ""))[:200], about=about)
            self.store.prune_memories(npc["id"], keep=12)

        elif kind == "patch":
            # a world-level event that rewrites the rules of the game itself
            target = str(ch.get("patch_kind") or ch.get("target_kind") or "rule")
            reason = str(ch.get("reason") or ch.get("note") or "")[:200]
            if self.rules is None:
                return
            if target == "rule":
                self.rules.set_rule(str(ch.get("key", "")), ch.get("value"), reason=reason,
                                    tick=tick, source="world")
            elif target == "hook":
                self.rules.add_hook(str(ch.get("hook", "")), str(ch.get("expr", "")),
                                    reason=reason, tick=tick, source="world")
            elif target == "code":
                self.rules.add_code_patch(str(ch.get("source", "")), reason=reason,
                                          tick=tick, source_tag="world")

        elif kind == "nation" and lod in (LOD_REGION, LOD_WORLD):
            name = str(ch.get("name", "")).strip()
            if not name:
                return
            nation = self.store.get_nation(self.world_id, name)
            if not nation or not isinstance(ch.get("set"), dict):
                return
            allowed = {"gov", "tech", "magic", "summary"}
            patch = {k: str(v)[:120] for k, v in ch["set"].items() if k in allowed}
            if patch:
                self.store.upsert_nation(self.world_id, name, updated_tick=tick, **patch)

    def _effective_period(self, lod: int, distance: int) -> int:
        """Far-away scopes are ticked more coarsely than the one underfoot.

        Without this, a player who has explored 60 chunks would make all of them
        due every 6 hours, and the per-advance budget would never catch up.
        Ticking a chunk 30 tiles away once a day is plenty; the one you are
        standing in still gets its 6-hour granularity.
        """
        base = self.schedule[lod]
        if lod != LOD_CHUNK or not self.distance_scaling:
            return base
        bucket = min(8, max(1, distance // max(1, self.wm.chunk_size * 3)))
        return base * bucket

    def _npc_can_enter(self, npc: dict, x: int, y: int) -> bool:
        """NPCs obey exactly the same terrain rules as the player.

        They used to swim through forest, which made an NPC standing in the
        middle of a wood look reachable when the player was walled out.  The
        only allowance: an NPC currently stranded inside impassable terrain may
        step out of it, so legacy saves cannot trap anyone forever.

        The player's own cell is always excluded: two entities on one cell means
        the renderer draws one over the other and a character "vanishes".
        """
        if self._player_xy is not None and (x, y) == self._player_xy:
            return False
        tile = self.store.get_tile(self.world_id, x, y)
        if tile is None:
            return True
        if not is_solid(tile["terrain"]):
            return not any(o.get("solid") for o in self.store.objects_at(self.world_id, x, y))
        here = self.store.get_tile(self.world_id, int(npc["x"]), int(npc["y"]))
        return here is not None and is_solid(here["terrain"])

    def _npc_line(self, n: dict) -> str:
        """One NPC rendered for a prompt: state now + what it just did.

        Without the per-NPC history the model re-runs the same beat ("flees into
        the shaft") on every catch-up step, because the shared event window has
        long since scrolled past the previous occurrence.
        """
        bits = [f"[{n['name']}@{n['x']},{n['y']},{n['role']},HP{n['hp']}/{n['hp_max']},"
                f"心情{mood_label(n.get('mood')) or '平静'}"]
        if n.get("status"):
            bits.append(f"状态{n['status']}")
            prev_status = str((n.get("state") or {}).get("prev_status") or "").strip()
            if prev_status and prev_status not in str(n["status"]) and "原为" not in str(n["status"]):
                bits.append(f"(旧状态：{prev_status[:24]})")
        if n.get("appearance"):
            bits.append(f"外貌{n['appearance'][:24]}")
        line = "".join(bits) + "]"
        # give the model the substrate's numbers, so it narrates facts instead
        # of inventing whether someone is hungry
        line += f"(需求：{sim_digest(n, int((n.get('updated_tick') or 0)))})"
        last = (n.get("state") or {}).get("last")
        if last:
            line += f"(上一步：{str(last)[:40]})"
        mem = self.store.npc_memories(n["id"], 1)
        if mem:
            line += f"(记得：{mem[0]['text'][:30]})"
        prior = [e for e in self.store.events_mentioning(self.world_id, n["name"], limit=4)
                 if (e.get("summary") or "").strip()][-2:]
        if prior:
            line += "。近事：" + "；".join(e["summary"][:44] for e in prior)
        return line[:220]

    def _npc_any(self, name: str) -> Optional[dict]:
        if not name:
            return None
        row = self.store.conn.execute(
            "SELECT * FROM npcs WHERE world_id=? AND name=? ORDER BY alive DESC, id LIMIT 1",
            (self.world_id, name),
        ).fetchone()
        if row is None:
            return None
        return self.store._npc(row) if hasattr(self.store, "_npc") else dict(row)

    def _about_exists(self, about: str) -> bool:
        about = str(about or "").strip()
        generic = {"玩家", "旅人", "你", "自己", "我", "此地", "这里", "世界", "众人",
                   "所有人", "村子", "村庄", "城镇", "这片土地", "附近", "周围"}
        if not about or about in generic:
            return True
        for sql in (
            "SELECT name FROM npcs WHERE world_id=? AND name=?",
            "SELECT name FROM nations WHERE world_id=? AND name=?",
            "SELECT name FROM objects WHERE world_id=? AND name=?",
            "SELECT name FROM nodes WHERE world_id=? AND name=?",
            "SELECT title AS name FROM story WHERE world_id=? AND title=?",
        ):
            if self.store.conn.execute(sql, (self.world_id, about)).fetchone():
                return True
        player = self.store.get_player(self.world_id) or {}
        return about == str(player.get("name") or "旅人")

    def _entity_exists(self, kind: str, name: str) -> bool:
        if not name:
            return False
        if kind == "nation":
            return self.store.get_nation(self.world_id, name) is not None
        return self._npc_any(name) is not None

    def _in_scope(self, node: dict, x: int, y: int) -> bool:
        return node["x"] <= x < node["x"] + node["w"] and node["y"] <= y < node["y"] + node["h"]

    # ------------------------------------------------------------------ drift
    def _npc_drift(self, px: int, py: int, tick: int) -> None:
        """Tiny amount of Python-side NPC life so the world moves without LLM calls."""
        for npc in self.store.npcs_near(self.world_id, px, py, 10, limit=20):
            if hash_unit("drift", npc["id"], tick) > 0.35:
                continue
            dx, dy = 0, 0
            if npc.get("hostile"):
                dx = 1 if px > npc["x"] else (-1 if px < npc["x"] else 0)
                dy = 1 if py > npc["y"] else (-1 if py < npc["y"] else 0)
                if abs(px - npc["x"]) + abs(py - npc["y"]) <= 1:
                    continue
            else:
                if hash_unit("dx", npc["id"], tick) > 0.5:
                    dx = 1 if hash_unit("sx", npc["id"], tick) > 0.5 else -1
                else:
                    dy = 1 if hash_unit("sy", npc["id"], tick) > 0.5 else -1
            nx, ny = npc["x"] + dx, npc["y"] + dy
            if (nx, ny) == (px, py):
                # an NPC must never end up standing on the player: the two would
                # render at the same cell and the NPC would seem to vanish
                continue
            if not self._npc_can_enter(npc, nx, ny):
                continue
            self.store.update_npc(npc["id"], x=nx, y=ny, updated_tick=tick)

    # ---------------------------------------------------------------- helpers
    def _fit_budget(self, prompt_text: str) -> str:
        """Trim the middle (the digests) but never the tail (the output schema).

        Dropping from the end used to cut off the JSON contract and the
        world-coordinate rule, which is far worse than losing a few neighbours.
        """
        if estimate_tokens(prompt_text) <= _MAX_TOKEN_TASKS:
            return prompt_text
        lines = prompt_text.split("\n")
        tail = lines[-6:]
        out: List[str] = []
        for line in lines[:-6]:
            out.append(line)
            if estimate_tokens("\n".join(out + tail)) > _MAX_TOKEN_TASKS:
                out.pop()
                out.append("…（上下文过长，已省略部分邻接信息）")
                break
        return "\n".join(out + tail)
