"""Hierarchical (LOD) world generation.

The map is a tree:

    world (LOD 0)                -- cosmology, magic, tech, nations
      └ region (LOD 1, 512)      -- climate, biome mix, cultures
          └ zone (LOD 2, 128)    -- local area, notable sites, NPC seeds
              └ chunk (LOD 3, 16) -- a 16x16 tile matrix + features + NPCs
                  └ tile          -- one cell, lazily described
                      └ object    -- one entity on a tile

Only ancestors of the player's position are ever generated, and each level is
asked for a *summary* that becomes the entire context for its children.  That
is what keeps the model inside its context window: a chunk prompt never sees
more than one parent summary plus a handful of digests.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from . import prompts
from .config import cfg_get
from .db import Store
from .genres import (
    clean_world_text,
    looks_like_terrain_labels,
    normalize_glossary,
    normalize_touchstones,
    resolve_genre,
    sanitize_world_style,
    validate_world_style,
)
from .llm import LLMClient
from .rng import fbm, hash_int, jitter, weighted_pick
from .terrain import (
    CODE_TO_TERRAIN,
    default_desc,
    is_solid,
    normalize,
    normalize_kind,
    normalize_mix,
    symbol_of,
)


def _present(v) -> bool:
    return v not in (None, "", [], {})


def _clean_text_list(values, limit: int, max_len: int) -> List[str]:
    if not isinstance(values, (list, tuple)):
        return []
    out: List[str] = []
    for value in values[:limit]:
        cleaned = clean_world_text(value)[:max_len]
        if cleaned:
            out.append(cleaned)
    return out


def _clean_label_map(raw) -> Dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, str] = {}
    for key, value in list(raw.items())[:24]:
        label = clean_world_text(value)[:12]
        if label:
            out[key] = label
    return out


def _field(data: dict, *keys, default=""):
    """First non-empty value matching any of ``keys``, anywhere in the object.

    Local models drift on both *shape* and *names*:

    * names:  ``name`` / ``world_name`` / ``region_name`` / ``area_name``
    * shape:  ``{"zone": {"data": {"name": "灰雾铁锈回廊"}}}``

    So we do a shallow breadth-first walk (parents before children, at most a
    dozen containers) and accept exact keys plus ``_<key>`` suffixes.  Being
    lenient is far cheaper than another 45-second regeneration.
    """
    if not isinstance(data, dict):
        return default
    queue = [data]
    visited = 0
    while queue and visited < 12:
        cur = queue.pop(0)
        if not isinstance(cur, dict):
            continue
        visited += 1
        norm = {str(k).strip().lower(): v for k, v in cur.items() if _present(v)}
        for k in keys:
            if str(k).lower() in norm:
                return norm[str(k).lower()]
        for k in keys:
            suffix = "_" + str(k).lower()
            for dk, v in norm.items():
                if dk.endswith(suffix):
                    return v
        queue.extend(v for v in cur.values() if isinstance(v, dict))
    return default

LOD_WORLD, LOD_REGION, LOD_ZONE, LOD_CHUNK = 0, 1, 2, 3
LOD_NAMES = {LOD_WORLD: "world", LOD_REGION: "region", LOD_ZONE: "zone", LOD_CHUNK: "chunk"}

_OBJ_SOLID = {"rock": 1, "ruin": 1, "building": 1, "tree": 1, "arcane": 0, "plant": 0,
              "ore": 1, "water": 0, "track": 0, "item": 0, "altar": 1, "corpse": 0}


class WorldManager:
    def __init__(self, store: Store, llm: LLMClient, cfg: Dict[str, Any], logger=None,
                 world_id: Optional[int] = None):
        self.store = store
        self.llm = llm
        self.cfg = cfg
        self.logger = logger
        self.world_id = world_id
        self.region_size = int(cfg_get(cfg, "world.region_size", 512))
        self.zone_size = int(cfg_get(cfg, "world.zone_size", 128))
        self.chunk_size = int(cfg_get(cfg, "world.chunk_size", 16))
        self.max_nations = int(cfg_get(cfg, "world.max_nations", 8))
        self.max_npcs_per_chunk = int(cfg_get(cfg, "world.max_npcs_per_chunk", 3))

    # ------------------------------------------------------------------ world
    def create(self, seed: Optional[int] = None, hint: str = "",
               genre: Optional[str] = None) -> Dict[str, Any]:
        seed = int(seed if seed is not None else cfg_get(self.cfg, "world.seed", 1))
        raw_genre = genre if genre not in (None, "") else cfg_get(self.cfg, "world.genre", "frontier")
        genre_key, preset = resolve_genre(raw_genre, seed, logger=self.logger)
        data: Dict[str, Any] = {}
        feedback: Any = ""
        issues: List[str] = []
        # One retry with explicit reasons (F-53); then sanitize bounds.
        for attempt in range(2):
            msgs = prompts.build(
                "", prompts.world_task(seed, hint, genre=genre_key, feedback=feedback))
            data = self.llm.json(msgs, task="world", max_tokens=1800,
                                 temperature=0.9, default={})
            issues = validate_world_style(data, preset)
            if not issues:
                break
            if self.logger:
                self.logger.warning("世界风格校验未通过(第 %d 次): %s",
                                    attempt + 1, "；".join(issues[:4]))
            feedback = issues if attempt == 0 else ""
        style = sanitize_world_style(data if isinstance(data, dict) else {}, preset)
        if issues:
            merged = dict(data) if isinstance(data, dict) else {}
            merged.update(style)
            remaining = validate_world_style(merged, preset)
            if self.logger:
                self.logger.info("世界风格已按规则收敛：剩余问题 %d 条", len(remaining))

        name = clean_world_text(_field(data, "name", "world_name", "title"),
                                "无名之地")[:24]
        era = clean_world_text(_field(data, "era", "epoch", "age"), "黎明纪")[:24]
        summary = clean_world_text(_field(data, "summary", "overview", "description"))
        world_data = {
            "genre": genre_key,
            "premise": style["premise"],
            "glossary": style["glossary"],
            "touchstones": style["touchstones"],
            "tension": style["tension"],
            "player_hook": style["player_hook"],
            "cosmology": clean_world_text(
                _field(data, "cosmology", "creation", "origin")),
            "magic_system": clean_world_text(
                _field(data, "magic_system", "magic", "magic_rules")),
            "tech_baseline": clean_world_text(
                _field(data, "tech_baseline", "tech", "technology")),
            # which backend authored this save — mixing backends silently
            # replaces real content with mock content, so we refuse by default
            "backend": getattr(self.llm, "backend_name", "unknown"),
        }
        self.world_id = self.store.create_world(name, seed, era, summary, world_data)
        world_node_size = self.region_size * 8
        self.store.upsert_node(self.world_id, LOD_WORLD, 0, 0, world_node_size, world_node_size,
                               "world", name, summary, world_data, None, tick=0)

        nation_names = set()
        raw_nations = _field(data, "nations", "countries", "kingdoms", default=[])
        for nation in (raw_nations if isinstance(raw_nations, list) else [])[: self.max_nations]:
            if not isinstance(nation, dict) or not nation.get("name"):
                continue
            nation_name = clean_world_text(nation.get("name"))[:24]
            if not nation_name:
                continue
            nation_names.add(nation_name)
            self.store.upsert_nation(
                self.world_id, nation_name,
                race=clean_world_text(nation.get("race", ""))[:24],
                gov=clean_world_text(nation.get("gov", ""))[:24],
                tech=clean_world_text(nation.get("tech", ""))[:24],
                magic=clean_world_text(nation.get("magic", ""))[:24],
                capital_x=int(nation.get("capital_x", 0) or 0),
                capital_y=int(nation.get("capital_y", 0) or 0),
                resources=_clean_text_list(nation.get("resources"), 6, 16),
                summary=clean_world_text(nation.get("summary", ""))[:200],
            )
        # seed the diplomacy graph; only edges between nations we actually created
        raw_relations = _field(data, "relations", "diplomacy", "nation_relations", default=[])
        for rel in (raw_relations if isinstance(raw_relations, list) else [])[:12]:
            if not isinstance(rel, dict):
                continue
            a = clean_world_text(_field(rel, "a", "from", "source"))[:24]
            b = clean_world_text(_field(rel, "b", "to", "target"))[:24]
            if a not in nation_names or b not in nation_names or a == b:
                continue
            kind = clean_world_text(
                _field(rel, "kind", "type", "relation"), "中立")[:16] or "中立"
            self.store.upsert_relation(
                self.world_id, "nation", a, "nation", b,
                kind=kind,
                value=int(_field(rel, "value", "score", default=0) or 0),
                note=clean_world_text(_field(rel, "note", "reason", "desc"))[:160],
                tick=0,
            )
        self.store.add_event(self.world_id, 0, LOD_WORLD, None, 0, 0, "genesis", "",
                             {"action": "world_created", "name": name, "era": era},
                             source="engine")
        self.store.commit()
        return self.store.get_world(self.world_id)

    def load(self, world_id: int) -> Dict[str, Any]:
        self.world_id = world_id
        w = self.store.get_world(world_id)
        if not w:
            raise ValueError(f"world {world_id} not found")
        self._migrate_legacy_glossary(w)
        return w

    def _migrate_legacy_glossary(self, world: Optional[dict] = None) -> None:
        """Old saves kept terrain symbol labels under ``data.glossary``."""
        world = world or self.store.get_world(self.world_id)
        if not world:
            return
        data = dict(world.get("data") or {})
        raw = data.get("glossary")
        if looks_like_terrain_labels(raw):
            labels = dict(data.get("terrain_labels") or {})
            labels.update({str(k): str(v) for k, v in raw.items()})
            data["terrain_labels"] = labels
            data["glossary"] = {}
            self.store.update_world(self.world_id, data=data)
            self.store.commit()
            world["data"] = data

    def world_node(self) -> dict:
        node = self.store.get_node(self.world_id, LOD_WORLD, 0, 0)
        if node is None:
            raise RuntimeError("world node missing; call create() first")
        return node

    def glossary(self) -> Dict[str, str]:
        """Local names the model invented for terrain codes, e.g. {'s': '硫磺沙脊'}."""
        world = self.store.get_world(self.world_id) or {}
        data = world.get("data") or {}
        raw = data.get("terrain_labels")
        if not isinstance(raw, dict):
            legacy = data.get("glossary")
            raw = legacy if looks_like_terrain_labels(legacy) else {}
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def lore_glossary(self) -> Dict[str, str]:
        """Concept glossary shared by prompts (F-51), never terrain labels."""
        world = self.store.get_world(self.world_id) or {}
        raw = (world.get("data") or {}).get("glossary")
        if looks_like_terrain_labels(raw):
            return {}
        return normalize_glossary(raw)

    def merge_glossary(self, names) -> None:
        """Record the model's wording for terrain codes so the legend can explain them."""
        if not isinstance(names, dict) or not names:
            return
        world = self.store.get_world(self.world_id) or {}
        data = dict(world.get("data") or {})
        legacy = data.get("glossary")
        if looks_like_terrain_labels(legacy):
            # migrate old saves so new concept terms keep this slot
            merged_old = dict(data.get("terrain_labels") or {})
            merged_old.update({str(k): str(v) for k, v in legacy.items()})
            data["terrain_labels"] = merged_old
            data["glossary"] = {}
        glossary = dict(data.get("terrain_labels") or {})
        changed = False
        for key, value in list(names.items())[:24]:
            label = clean_world_text(value)[:12]
            if not label:
                continue
            raw = str(key).strip()
            code = raw if raw in CODE_TO_TERRAIN else symbol_of(normalize(raw))
            if code and glossary.get(code) != label:
                glossary[code] = label
                changed = True
        if changed:
            data["terrain_labels"] = glossary
            self.store.update_world(self.world_id, data=data)
            self.store.commit()

    def world_bible(self, extra: str = "") -> str:
        world = self.store.get_world(self.world_id) or {}
        nations = self.store.list_nations(self.world_id)
        return prompts.world_bible(world, nations, extra)

    # ------------------------------------------------------------- coordinates
    def bbox(self, lod: int, tx: int, ty: int) -> Tuple[int, int, int]:
        size = {LOD_REGION: self.region_size, LOD_ZONE: self.zone_size,
                LOD_CHUNK: self.chunk_size, LOD_WORLD: self.region_size * 8}[lod]
        return (tx // size) * size, (ty // size) * size, size

    def ensure_node(self, lod: int, tx: int, ty: int) -> dict:
        nx, ny, size = self.bbox(lod, tx, ty)
        node = self.store.get_node(self.world_id, lod, nx, ny)
        if node:
            return node
        if lod == LOD_WORLD:
            return self.world_node()

        parent = self.ensure_node(lod - 1, nx, ny)
        tick = self.tick()
        if lod == LOD_REGION:
            name, summary, data = self._gen_region(parent, nx, ny, size)
        elif lod == LOD_ZONE:
            name, summary, data = self._gen_zone(parent, nx, ny, size)
        else:
            name, summary, data = self._gen_chunk(parent, nx, ny, size)

        self.store.upsert_node(self.world_id, lod, nx, ny, size, size, LOD_NAMES[lod],
                               name, summary, data, parent["id"], tick=tick)
        node = self.store.get_node(self.world_id, lod, nx, ny)
        self.store.add_event(self.world_id, tick, lod, node["id"], nx + size // 2, ny + size // 2,
                             "generation", "", {"action": "generated", "lod": lod, "name": name},
                             source="engine")
        if lod == LOD_CHUNK:
            self._materialize_chunk(node)
        self.store.commit()
        return self.store.get_node(self.world_id, lod, nx, ny)

    def chunk_at(self, tx: int, ty: int) -> dict:
        return self.ensure_node(LOD_CHUNK, tx, ty)

    def zone_at(self, tx: int, ty: int) -> dict:
        return self.ensure_node(LOD_ZONE, tx, ty)

    def region_at(self, tx: int, ty: int) -> dict:
        return self.ensure_node(LOD_REGION, tx, ty)

    def ancestors(self, tx: int, ty: int) -> List[dict]:
        return [self.ensure_node(lod, tx, ty) for lod in (LOD_REGION, LOD_ZONE, LOD_CHUNK)]

    def ensure_area(self, x0: int, y0: int, x1: int, y1: int) -> int:
        """Generate every chunk covering the rectangle.  Returns chunks created."""
        created = 0
        cs = self.chunk_size
        for cx in range((x0 // cs) * cs, x1 + 1, cs):
            for cy in range((y0 // cs) * cs, y1 + 1, cs):
                if self.store.get_node(self.world_id, LOD_CHUNK, cx, cy) is None:
                    self.ensure_node(LOD_CHUNK, cx, cy)
                    created += 1
        return created

    # ------------------------------------------------------------------ tick
    def tick(self) -> int:
        return int(self.store.get_world_tick(self.world_id))

    # -------------------------------------------------------- level generators
    def _gen_region(self, parent: dict, nx: int, ny: int, size: int) -> Tuple[str, str, dict]:
        seed = int(self.store.get_world(self.world_id)["seed"])
        hint = parent.get("summary", "")[:100]
        msgs = prompts.build(self.world_bible(),
                             prompts.region_task(seed, parent.get("name", ""), nx, ny, size, hint))
        data = self.llm.json(msgs, task="region", max_tokens=900, temperature=0.85, default={})
        name = clean_world_text(_field(data, "name", "region_name", "title"),
                                f"无名区域{nx},{ny}")[:30]
        summary = clean_world_text(_field(data, "summary", "overview", default=""))
        mix = normalize_mix(_field(data, "biome_mix", "biomes", "terrain_mix", default=None))
        norm = {
            "climate": clean_world_text(_field(data, "climate", "weather_pattern"))[:40],
            "biome_mix": [[n, w] for n, w in mix],
            "cultures": _clean_text_list(data.get("cultures"), 5, 60),
            "nations_present": _clean_text_list(data.get("nations_present"), 6, 30),
            "features": self._clean_features(data.get("features"), size),
            "hazards": _clean_text_list(data.get("hazards"), 5, 40),
        }
        return name, summary, norm

    def _gen_zone(self, parent: dict, nx: int, ny: int, size: int) -> Tuple[str, str, dict]:
        seed = int(self.store.get_world(self.world_id)["seed"])
        msgs = prompts.build(self.world_bible(), prompts.zone_task(seed, parent, nx, ny, size))
        data = self.llm.json(msgs, task="zone", max_tokens=900, temperature=0.8, default={})
        name = clean_world_text(_field(data, "name", "zone_name", "title"),
                                f"无名之地{nx},{ny}")[:30]
        summary = clean_world_text(_field(data, "summary", "overview", default=""))
        mix_raw = _field(data, "biome_mix", "biomes", "terrain_mix", default=None)
        if not mix_raw:
            mix_raw = (parent.get("data") or {}).get("biome_mix")
        seeds = []
        raw_seeds = data.get("npc_seeds")
        for s in (raw_seeds if isinstance(raw_seeds, list) else [])[:3]:
            if not isinstance(s, dict):
                continue
            seed_name = clean_world_text(s.get("name"))[:20]
            if not seed_name:
                continue
            seeds.append({
                "name": seed_name,
                "race": clean_world_text(s.get("race"))[:16],
                "role": clean_world_text(s.get("role"))[:20],
                "personality": clean_world_text(s.get("personality"))[:60],
            })
        norm = {
            "biome_mix": [[n, w] for n, w in normalize_mix(mix_raw)],
            "features": self._clean_features(data.get("features"), size),
            "hazards": _clean_text_list(data.get("hazards"), 5, 40),
            "npc_seeds": seeds,
        }
        return name, summary, norm

    def _gen_chunk(self, parent: dict, nx: int, ny: int, size: int) -> Tuple[str, str, dict]:
        seed = int(self.store.get_world(self.world_id)["seed"])
        # Give the model the neighbours that already exist so it stops re-inventing
        # the same people in adjacent chunks (which used to produce 枯井婆·2/·3).
        center_x, center_y = nx + size // 2, ny + size // 2
        nearby = self.store.npcs_near(self.world_id, center_x, center_y,
                                      size * 2, limit=24)
        existing = [{"name": n["name"], "race": n.get("race", ""),
                     "role": n.get("role", "")} for n in nearby]
        # sibling chunk names in the same parent zone: without these the model
        # happily generated "冷窖坡" four times and "半塌驿墙" three times.
        sibling_names = []
        sibling_pos: Dict[str, Tuple[int, int]] = {}
        try:
            for n in self.store.children_of(parent["id"]):
                if int(n.get("lod") or 0) != LOD_CHUNK:
                    continue
                sname = str(n.get("name") or "").strip()
                if sname and sname not in sibling_names:
                    sibling_names.append(sname)
                    sibling_pos[sname] = (int(n.get("x") or 0), int(n.get("y") or 0))
        except Exception:  # noqa: BLE001 - prompt hint is best-effort
            sibling_names = []
            sibling_pos = {}
        # Parent zone features (a ruined wall, a stream, a stele base) are also
        # obvious names the model copies for every new chunk; include them in
        # the forbidden list alongside existing sibling chunk names.
        parent_features = []
        try:
            pdata = parent.get("data") or {}
            for feat in (pdata.get("features") or []):
                if isinstance(feat, dict):
                    fname = str(feat.get("name") or "").strip()
                    if fname and fname not in parent_features:
                        parent_features.append(fname)
        except Exception:  # noqa: BLE001
            parent_features = []
        used_places = list(dict.fromkeys(sibling_names + parent_features))
        msgs = prompts.build(self.world_bible(),
                             prompts.chunk_task(seed, parent, nx, ny, size,
                                                existing_npcs=existing,
                                                existing_places=used_places))
        data = self.llm.json(msgs, task="chunk", max_tokens=1100, temperature=0.65, default={})
        # F-16: the model authors the place name; coordinates are a fallback only.
        name = clean_world_text(
            _field(data, "name", "place_name", "chunk_name", "title"))[:8]
        if not name or name.startswith("地块") or "," in name:
            name = f"地块 {nx},{ny}"
        # Prompts alone did not stop the local model from naming two adjacent
        # chunks 「断碑石座」 in one look; disambiguate deterministically.
        if name in used_places:
            base = name[:6]
            dx = dy = 0
            if name in sibling_pos:
                ex, ey = sibling_pos[name]
                dx, dy = nx - ex, ny - ey
            if dx > 0:
                dirs = ["东梁", "北岗", "西坳", "南坡"]
            elif dx < 0:
                dirs = ["西梁", "北岗", "东梁", "南坡"]
            elif dy > 0:
                dirs = ["南坡", "东梁", "西坳", "北岗"]
            else:
                dirs = ["北岗", "东梁", "西坳", "南坡"]
            candidate = name
            for suffix in dirs:
                candidate = (base + suffix)[:8]
                if candidate not in used_places:
                    break
            if candidate in used_places:
                i = 2
                while f"{base}{i}" in used_places:
                    i += 1
                candidate = f"{base}{i}"[:8]
            name = candidate
        parent_name = clean_world_text(parent.get("name", ""))
        summary = clean_world_text(_field(data, "summary", "overview"),
                                   f"{parent_name}的一部分")
        patches = _field(data, "patches", "regions", "areas", "tiles_layout", default=None)
        if isinstance(patches, list) and patches:
            rows = self._rows_from_patches(patches, seed, nx, ny, size, parent)
        else:
            rows = self._clean_rows(data.get("rows"), seed, nx, ny, size, parent)
        # remember the model's own wording for the terrain codes it used, so the
        # legend can say "s=沙地·硫磺沙脊" instead of an unexplained "s"
        self.merge_glossary(_clean_label_map(
            _field(data, "terrain_names", "glossary", "terrain_labels", default=None)))
        npcs_out = []
        raw_npcs = data.get("npcs")
        for n in (raw_npcs if isinstance(raw_npcs, list) else [])[: self.max_npcs_per_chunk]:
            if not isinstance(n, dict):
                continue
            npcs_out.append({
                "x": self._clamp_int(n.get("x"), 0, size - 1),
                "y": self._clamp_int(n.get("y"), 0, size - 1),
                "name": clean_world_text(n.get("name"), "无名者")[:20] or "无名者",
                "race": clean_world_text(n.get("race"))[:16],
                "role": clean_world_text(n.get("role"))[:20],
                "personality": clean_world_text(n.get("personality"))[:60],
                "appearance": clean_world_text(
                    _field(n, "appearance", "look"))[:80],
                "traits": _clean_text_list(
                    _field(n, "traits", "disabilities", default=[]), 4, 8),
            })
        relations_out = []
        raw_rels = data.get("relations")
        for rel in (raw_rels if isinstance(raw_rels, list) else [])[:6]:
            if not isinstance(rel, dict):
                continue
            a = clean_world_text(rel.get("a"))[:20].strip()
            b = clean_world_text(rel.get("b"))[:20].strip()
            if not a or not b:
                continue
            try:
                value = max(-5, min(5, int(float(rel.get("value", 0) or 0))))
            except (TypeError, ValueError, OverflowError):
                value = 0
            relations_out.append({
                "a": a,
                "b": b,
                "kind": clean_world_text(rel.get("kind"))[:16] or "同乡",
                "value": value,
                "note": clean_world_text(rel.get("note"))[:160],
            })
        norm = {
            "rows": rows,
            "weather": clean_world_text(data.get("weather"), "晴")[:20] or "晴",
            "features": self._clean_features(data.get("features"), size),
            # NB: every field the model produced must be carried through.  This
            # normalisation used to whitelist a few keys and silently dropped
            # `appearance` and `traits`, so blindness/one-eye never reached the
            # database and the NPC could not be held to its own description.
            "npcs": npcs_out,
            "relations": relations_out,
            "parent_zone": parent_name,
        }
        return name, summary, norm

    # ------------------------------------------------------------- materialise
    def _materialize_chunk(self, node: dict) -> None:
        """Write tiles, objects and NPCs for a freshly generated chunk to the DB."""
        data = node.get("data") or {}
        node_id = node.get("id")
        rows = data.get("rows") or []
        cs = self.chunk_size
        ox, oy = node["x"], node["y"]
        tick = self.tick()
        for j in range(cs):
            row = rows[j] if j < len(rows) else ""
            for i in range(cs):
                terr = CODE_TO_TERRAIN.get(row[i], "grass") if i < len(row) else "grass"
                self.store.upsert_tile(self.world_id, ox + i, oy + j, terr,
                                       biome=normalize(terr), desc="", tick=tick)

        # Move any passable region in this chunk that is still walled off from
        # already generated neighbours (the per-chunk _connect_passable only
        # links components inside this 16x16 block).
        self._link_chunk_to_neighbors(node)

        for feat in data.get("features", []):
            fx, fy = ox + int(feat["x"]), oy + int(feat["y"])
            kind = str(feat.get("kind", "object"))
            self.store.add_object(self.world_id, fx, fy, kind, str(feat.get("name", ""))[:30],
                                  str(feat.get("desc", ""))[:200],
                                  solid=_OBJ_SOLID.get(kind, 0), tick=tick)

        name_map = {}
        skipped = set()
        occupied: set = set()
        for n in data.get("npcs", []):
            original = str(n.get("name", "无名者")).strip()[:20] or "无名者"
            # Adjacent chunks used to get suffixed clones (枯井婆·2/·3) when they
            # independently invented the same person.  One name is one person:
            # skip the duplicate instead of splitting the identity.
            if original in name_map or self.store.find_npc_by_name(self.world_id, original):
                skipped.add(original)
                if self.logger:
                    self.logger.info("skip duplicate NPC %s in chunk (%d,%d)",
                                     original, ox, oy)
                continue
            name = original
            name_map[original] = name
            # The model picks NPC coordinates freely and happily drops people
            # inside a forest or a lake, where the player can never reach them.
            # Snap them to the nearest walkable tile inside the chunk instead.
            nx, ny = self._open_tile(ox, oy, cs, ox + int(n["x"]), oy + int(n["y"]), occupied)
            occupied.add((nx, ny))
            self.store.add_npc(
                self.world_id, nx, ny,
                name, race=str(n.get("race", "")), role=str(n.get("role", "")),
                personality=str(n.get("personality", "")),
                appearance=str(_field(n, "appearance", "look", "features", default=""))[:80],
                node_id=node_id, tick=tick,
                state={"traits": [str(t)[:8] for t in (n.get("traits") or [])][:4]},
            )

        # relationships declared with this chunk
        declared = 0
        for rel in (data.get("relations") or [])[:6]:
            if not isinstance(rel, dict):
                continue
            a_raw = clean_world_text(rel.get("a")).strip()
            a = name_map.get(a_raw, "")
            b_raw = clean_world_text(rel.get("b")).strip()
            if not b_raw or a_raw in skipped or b_raw in skipped:
                continue
            if b_raw in name_map:
                b = name_map[b_raw]
                b_kind = "npc"
            else:
                b = b_raw
                b_kind = "nation"
            if not a or not b:
                continue
            if b_kind == "nation" and self.store.get_nation(self.world_id, b) is None:
                continue
            try:
                rel_value = max(-5, min(5, int(float(rel.get("value", 0) or 0))))
            except (TypeError, ValueError, OverflowError):
                rel_value = 0
            self.store.upsert_relation(
                self.world_id, "npc", a, b_kind, b,
                kind=clean_world_text(rel.get("kind"))[:16] or "同乡",
                value=rel_value,
                note=clean_world_text(rel.get("note"))[:160], tick=tick,
            )
            declared += 1

        # Guarantee the social graph is connected even when the model returns no
        # relations: co-located people at least know each other.  Neutral and
        # factual, so it cannot fabricate drama.
        spawned = list(name_map.values())
        if declared == 0 and len(spawned) >= 2:
            anchor = spawned[0]
            for other in spawned[1:]:
                self.store.upsert_relation(
                    self.world_id, "npc", anchor, "npc", other, "同乡", 1,
                    "在同一片区域活动，彼此认得。", tick=tick,
                )

    def _open_tile(self, ox: int, oy: int, size: int, tx: int, ty: int,
                   occupied: set | None = None) -> Tuple[int, int]:
        """Nearest walkable, unoccupied tile inside this chunk (ring search)."""
        occupied = occupied or set()

        player = self.store.get_player(self.world_id) or {}
        player_xy = (int(player.get("x", -9999)), int(player.get("y", -9999))) if player else None

        def walkable(x: int, y: int) -> bool:
            if not (ox <= x < ox + size and oy <= y < oy + size):
                return False
            if (x, y) in occupied or (player_xy and (x, y) == player_xy):
                return False
            tile = self.store.get_tile(self.world_id, x, y)
            if tile is None or is_solid(tile["terrain"]):
                return False
            return not any(o.get("solid") for o in self.store.objects_at(self.world_id, x, y))

        if walkable(tx, ty):
            return tx, ty
        for r in range(1, size):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    if walkable(tx + dx, ty + dy):
                        if self.logger:
                            self.logger.info("NPC moved off impassable (%d,%d) -> (%d,%d)",
                                             tx, ty, tx + dx, ty + dy)
                        return tx + dx, ty + dy
        return tx, ty

    def _unique_npc_name(self, name: str) -> str:
        """Names are how the player and the engine address NPCs, so they must be
        unique — separate chunks can otherwise invent the same person twice."""
        name = name.strip()[:20] or "无名者"
        if not self.store.find_npc_by_name(self.world_id, name):
            return name
        for i in range(2, 32):
            candidate = f"{name}·{i}"
            if not self.store.find_npc_by_name(self.world_id, candidate):
                return candidate
        return f"{name}·{self.store.count_npcs(self.world_id)}"

    # ------------------------------------------------------------------- tiles
    def tile_at(self, x: int, y: int) -> dict:
        tile = self.store.get_tile(self.world_id, x, y)
        if tile is None:
            self.chunk_at(x, y)
            tile = self.store.get_tile(self.world_id, x, y)
        if tile is None:  # paranoid fallback
            self.store.upsert_tile(self.world_id, x, y, "grass", biome="grass")
            self.store.commit()
            tile = self.store.get_tile(self.world_id, x, y)
        return tile

    def ensure_tile_desc(self, x: int, y: int, force: bool = False) -> dict:
        tile = self.tile_at(x, y)
        if tile.get("desc") and not force:
            return tile
        chunk = self.ensure_node(LOD_CHUNK, x, y)
        zone = self.ensure_node(LOD_ZONE, x, y)
        neighbors = "、".join(
            f"{dx},{dy}:{self.tile_at(x+dx, y+dy)['terrain']}"
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (dx, dy) != (0, 0)
        )
        objects = prompts.digest_objects(self.store.objects_at(self.world_id, x, y))
        seed = int(self.store.get_world(self.world_id)["seed"]) + x * 7919 + y * 104729
        msgs = prompts.build(self.world_bible(),
                             prompts.tile_task(seed, tile, zone.get("name", ""),
                                               chunk.get("summary", ""), neighbors, objects))
        data = self.llm.json(msgs, task="tile", max_tokens=400, temperature=0.7, default={})
        name = clean_world_text(
            data.get("name"), default_desc(tile["terrain"]))
        desc = clean_world_text(data.get("desc"))
        detail = clean_world_text(data.get("detail"))
        data2 = dict(tile.get("data") or {})
        if detail:
            data2["detail"] = detail
        self.store.update_tile_fields(self.world_id, x, y, name=name, desc=desc, data=data2,
                                      explored=1, updated_tick=self.tick())
        self.store.commit()
        return self.store.get_tile(self.world_id, x, y)

    def mark_explored(self, x: int, y: int) -> None:
        self.store.update_tile_fields(self.world_id, x, y, explored=1, updated_tick=self.tick())

    # ----------------------------------------------------------------- helpers
    def _clean_features(self, raw, size: int) -> List[dict]:
        out: List[dict] = []
        if not isinstance(raw, (list, tuple)):
            return out
        for f in raw[:6]:
            if not isinstance(f, dict):
                continue
            out.append({
                "name": clean_world_text(_field(f, "name", "title"),
                                         "无名之物")[:30] or "无名之物",
                "kind": normalize_kind(str(_field(f, "kind", "type", default="object"))),
                "desc": clean_world_text(_field(f, "desc", "description"))[:200],
                "x": self._clamp_int(f.get("x"), 0, size - 1) if f.get("x") is not None else None,
                "y": self._clamp_int(f.get("y"), 0, size - 1) if f.get("y") is not None else None,
            })
        for f in out:
            if f["x"] is None or f["y"] is None:
                f["x"] = hash_int(self.world_id, "fx", f["name"], mod=size)
                f["y"] = hash_int(self.world_id, "fy", f["name"], mod=size)
        return out

    def _rows_from_patches(self, patches, seed: int, nx: int, ny: int, size: int,
                           parent: dict) -> List[str]:
        """Rasterise LLM-chosen terrain rectangles, filling gaps procedurally.

        Asking a 27B model for 256 exact characters degenerates almost every
        time; asking it for 3-6 rectangles it can reliably do, and rectangles
        are a much better expression of "there is a lake here, a ruin there".
        """
        mix = normalize_mix((parent.get("data") or {}).get("biome_mix"))
        grid: List[List[str]] = [[None] * size for _ in range(size)]  # type: ignore
        applied = 0
        for p in patches[:8]:
            if not isinstance(p, dict):
                continue
            terr = normalize(str(_field(p, "terrain", "biome", "kind", default="")))
            try:
                x, y = int(p.get("x", 0)), int(p.get("y", 0))
                w, h = int(p.get("w", 0)), int(p.get("h", 0))
            except (TypeError, ValueError, OverflowError):
                continue
            if w <= 0 or h <= 0:
                continue
            for j in range(max(0, y), min(size, y + h)):
                for i in range(max(0, x), min(size, x + w)):
                    grid[j][i] = symbol_of(terr)
            applied += 1
        if applied == 0:
            return [self._procedural_row(seed, nx, ny, j, size, mix) for j in range(size)]
        covered = sum(1 for row in grid for c in row if c is not None)
        if self.logger and covered < size * size * 0.4:
            self.logger.warning("chunk %s,%s patches cover only %.0f%% -> procedural fill",
                                nx, ny, 100.0 * covered / (size * size))
        for j in range(size):
            for i in range(size):
                if grid[j][i] is None:
                    grid[j][i] = self._procedural_cell(seed, nx + i, ny + j, mix)
        return ["".join(row) for row in grid]

    def _clean_rows(self, raw, seed: int, nx: int, ny: int, size: int, parent: dict) -> List[str]:
        """Validate the code matrix; strip junk, pad/repair, or regenerate.

        Real models occasionally emit separators (``=.=.``), spaces, short rows,
        or degenerate repeats (``..,,..,,``).  Illegal characters are dropped,
        short rows are padded from seeded noise, and a matrix with too little
        variety is replaced wholesale by procedural terrain seeded from the
        parent's LLM-chosen biome mix.  A chunk is therefore always usable.
        """
        mix = normalize_mix((parent.get("data") or {}).get("biome_mix"))
        legal = set(CODE_TO_TERRAIN.keys())
        out: List[str] = []
        good = 0
        for j in range(size):
            row = raw[j] if isinstance(raw, list) and j < len(raw) else None
            if isinstance(row, list):
                row = "".join(str(c) for c in row)
            cleaned = "".join(ch for ch in str(row or "") if ch in legal)
            if len(cleaned) >= size:
                out.append(cleaned[:size])
                good += 1
            elif len(cleaned) >= size // 2:
                cells = list(cleaned)
                for i in range(len(cells), size):
                    cells.append(self._procedural_cell(seed, nx + i, ny + j, mix))
                out.append("".join(cells))
            else:
                out.append(self._procedural_row(seed, nx, ny, j, size, mix))

        if good == 0 or not self._rows_are_sane(out, size):
            if self.logger:
                self.logger.warning("chunk %s,%s terrain matrix degenerate -> procedural from "
                                    "parent biome mix", nx, ny)
            # keep the model's implied base biome if we can read one
            base = self._dominant_char(out)
            if base:
                mix = [(CODE_TO_TERRAIN[base], 0.55)] + [(n, w) for n, w in mix if n != CODE_TO_TERRAIN[base]]
            out = [self._procedural_row(seed, nx, ny, j, size, mix) for j in range(size)]
        return self._connect_passable(out, size)

    @staticmethod
    def _connect_passable(rows: List[str], size: int) -> List[str]:
        """Carve a short entrance so isolated passable pockets are reachable.

        Models sometimes draw a secret chamber (``+++``) boxed in by ``#``;
        without an entrance its object can never be inspected or touched.
        Connect every passable component to the largest one by carving the
        cheapest solid path with the dominant local passable terrain.
        """
        grid = [list(row[:size].ljust(size, "#")) for row in rows[:size]]
        if not grid or not any(grid):
            return rows
        passable = lambda ch: not is_solid(CODE_TO_TERRAIN.get(ch, "grass"))
        seen = set()
        comps: List[List[Tuple[int, int]]] = []
        for y in range(size):
            for x in range(size):
                if (x, y) in seen or not passable(grid[y][x]):
                    continue
                comp: List[Tuple[int, int]] = []
                dq = deque([(x, y)])
                seen.add((x, y))
                while dq:
                    cx, cy = dq.popleft()
                    comp.append((cx, cy))
                    for nx2, ny2 in ((cx + 1, cy), (cx - 1, cy),
                                     (cx, cy + 1), (cx, cy - 1)):
                        if not (0 <= nx2 < size and 0 <= ny2 < size):
                            continue
                        if (nx2, ny2) in seen or not passable(grid[ny2][nx2]):
                            continue
                        seen.add((nx2, ny2))
                        dq.append((nx2, ny2))
                comps.append(comp)
        if len(comps) <= 1:
            return ["".join(r) for r in grid]
        main = set(max(comps, key=len))
        counts: Dict[str, int] = {}
        for comp in comps:
            for cx, cy in comp:
                ch = grid[cy][cx]
                counts[ch] = counts.get(ch, 0) + 1
        fill = max(counts.items(), key=lambda kv: kv[1])[0] if counts else "."
        INF = 10 ** 9
        dist = {cell: 0 for cell in main}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {
            cell: None for cell in main}
        dq = deque(main)
        while dq:
            cx, cy = dq.popleft()
            base_d = dist[(cx, cy)]
            for nx2, ny2 in ((cx + 1, cy), (cx - 1, cy),
                             (cx, cy + 1), (cx, cy - 1)):
                if not (0 <= nx2 < size and 0 <= ny2 < size):
                    continue
                cost = 0 if passable(grid[ny2][nx2]) else 1
                nd = base_d + cost
                cell = (nx2, ny2)
                if nd < dist.get(cell, INF):
                    dist[cell] = nd
                    parent[cell] = (cx, cy)
                    if cost == 0:
                        dq.appendleft(cell)
                    else:
                        dq.append(cell)
        for comp in comps:
            if any(cell in main for cell in comp):
                continue
            target = min(comp, key=lambda c: dist.get(c, INF))
            if dist.get(target, INF) >= INF:
                continue
            cur: Optional[Tuple[int, int]] = target
            while cur is not None and cur not in main:
                cx, cy = cur
                if not passable(grid[cy][cx]):
                    grid[cy][cx] = fill
                cur = parent.get(cur)
        return ["".join(r) for r in grid]

    def _carve_tile(self, x: int, y: int, terrain: str, tick: int) -> None:
        """Turn a solid tile into passable terrain for a generation-time link."""
        tile = self.store.get_tile(self.world_id, x, y) or {}
        data = dict(tile.get("data") or {})
        data.pop("detail", None)
        self.store.update_tile_fields(
            self.world_id, x, y, terrain=terrain, biome=normalize(terrain),
            name="", desc="", data=data, updated_tick=tick)

    def _link_chunk_to_neighbors(self, node: dict) -> int:
        """Carve a doorway from a freshly materialised chunk to its neighbours.

        ``_connect_passable`` only joins passable pockets inside one 16x16
        chunk.  A chunk whose passable area never touches a passable tile of an
        adjacent chunk stays sealed off from the rest of the map (an
        unreachable valley with NPCs and objects).  Run a 0-1 BFS from this
        chunk's passable tiles across the four adjacent generated chunks; carve
        the cheapest solid path to the nearest neighbouring passable tile.
        """
        cs = self.chunk_size
        ox, oy = int(node["x"]), int(node["y"])
        tick = self.tick()
        near = self.store.list_tiles(self.world_id, ox - cs, oy - cs,
                                     ox + 2 * cs - 1, oy + 2 * cs - 1)
        terrain: Dict[Tuple[int, int], str] = {
            (int(t["x"]), int(t["y"])): str(t.get("terrain") or "grass")
            for t in near
        }

        def inside(x: int, y: int) -> bool:
            return ox <= x < ox + cs and oy <= y < oy + cs

        mine = [xy for xy, tr in terrain.items()
                if inside(xy[0], xy[1]) and not is_solid(tr)]
        if not mine:
            return 0
        INF = 10 ** 9
        dist: Dict[Tuple[int, int], int] = {xy: 0 for xy in mine}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {
            xy: None for xy in mine}
        dq = deque(mine)
        target: Optional[Tuple[int, int]] = None
        while dq:
            cx, cy = dq.popleft()
            d = dist[(cx, cy)]
            if not inside(cx, cy) and not is_solid(terrain[(cx, cy)]):
                target = (cx, cy)
                break
            for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                nxt = (cx + dx, cy + dy)
                tr = terrain.get(nxt)
                if tr is None:
                    continue
                cost = 1 if is_solid(tr) else 0
                nd = d + cost
                if nd < dist.get(nxt, INF):
                    dist[nxt] = nd
                    parent[nxt] = (cx, cy)
                    if cost:
                        dq.append(nxt)
                    else:
                        dq.appendleft(nxt)
        # No neighbour generated yet, or already linked passably.
        if target is None or dist.get(target, 0) == 0:
            return 0
        counts: Dict[str, int] = {}
        for xy in mine:
            tr = terrain[xy]
            counts[tr] = counts.get(tr, 0) + 1
        fill = max(counts.items(), key=lambda kv: kv[1])[0]
        carved = 0
        cur: Optional[Tuple[int, int]] = target
        while cur is not None:
            if is_solid(terrain[cur]):
                self._carve_tile(cur[0], cur[1], fill, tick)
                carved += 1
            cur = parent.get(cur)
        if carved and self.logger:
            self.logger.info("chunk (%d,%d) linked to neighbours by carving %d tile(s)",
                             ox, oy, carved)
        return carved

    def repair_passable_connectivity(self, anchor: Optional[Tuple[int, int]] = None) -> int:
        """Join every materialised passable pocket to the anchor's region.

        Older saves can contain valleys sealed across chunk borders by the
        per-chunk generator.  Audit all materialised tiles once and carve the
        cheapest solid path from the anchor's component to each detached
        component.  Returns the number of solid tiles carved (0 if healthy).
        """
        cs = self.chunk_size
        nodes = self.store.nodes_of_lod(self.world_id, LOD_CHUNK)
        if not nodes:
            return 0
        x0 = min(int(n["x"]) for n in nodes)
        y0 = min(int(n["y"]) for n in nodes)
        x1 = max(int(n["x"]) for n in nodes) + cs - 1
        y1 = max(int(n["y"]) for n in nodes) + cs - 1
        terrain: Dict[Tuple[int, int], str] = {
            (int(t["x"]), int(t["y"])): str(t.get("terrain") or "grass")
            for t in self.store.list_tiles(self.world_id, x0, y0, x1, y1)
        }
        if not terrain:
            return 0

        def passable(xy: Tuple[int, int]) -> bool:
            tr = terrain.get(xy)
            return tr is not None and not is_solid(tr)

        start: Optional[Tuple[int, int]] = None
        if anchor is not None:
            cand = (int(anchor[0]), int(anchor[1]))
            if passable(cand):
                start = cand
        if start is None:
            player = self.store.get_player(self.world_id) or {}
            if player:
                cand = (int(player.get("x", 0)), int(player.get("y", 0)))
                if passable(cand):
                    start = cand
        if start is None:
            start = next((xy for xy in sorted(terrain) if passable(xy)), None)
        if start is None:
            return 0
        counts: Dict[str, int] = {}
        for tr in terrain.values():
            if not is_solid(tr):
                counts[tr] = counts.get(tr, 0) + 1
        fill = max(counts.items(), key=lambda kv: kv[1])[0] if counts else "grass"
        tick = self.tick()
        total = 0
        INF = 10 ** 9
        while True:
            main = {start}
            dq = deque([start])
            while dq:
                cx, cy = dq.popleft()
                for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                    nxt = (cx + dx, cy + dy)
                    if nxt in main or not passable(nxt):
                        continue
                    main.add(nxt)
                    dq.append(nxt)
            remaining = {xy for xy in terrain if passable(xy) and xy not in main}
            if not remaining:
                break
            dist: Dict[Tuple[int, int], int] = {xy: 0 for xy in main}
            parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {
                xy: None for xy in main}
            dq = deque(main)
            target: Optional[Tuple[int, int]] = None
            while dq:
                cx, cy = dq.popleft()
                d = dist[(cx, cy)]
                if (cx, cy) in remaining:
                    target = (cx, cy)
                    break
                for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                    nxt = (cx + dx, cy + dy)
                    tr = terrain.get(nxt)
                    if tr is None:
                        continue
                    cost = 1 if is_solid(tr) else 0
                    nd = d + cost
                    if nd < dist.get(nxt, INF):
                        dist[nxt] = nd
                        parent[nxt] = (cx, cy)
                        if cost:
                            dq.append(nxt)
                        else:
                            dq.appendleft(nxt)
            if target is None:
                break
            carved_path: List[Tuple[int, int]] = []
            cur = parent.get(target)
            while cur is not None:
                if is_solid(terrain[cur]):
                    carved_path.append(cur)
                cur = parent.get(cur)
            if not carved_path:
                break
            for xy in carved_path:
                self._carve_tile(xy[0], xy[1], fill, tick)
                terrain[xy] = fill
                total += 1
        if total and self.logger:
            self.logger.info("connectivity repair carved %d tile(s) in world", total)
        return total

    @staticmethod
    def _rows_are_sane(rows: List[str], size: int) -> bool:
        if not rows or len(rows) < size:
            return False
        chars = set("".join(rows))
        if len(chars) < 3:
            return False
        degenerate = 0
        half = size // 2
        for row in rows:
            if len(set(row)) <= 2 or row[:half] == row[half:]:
                degenerate += 1
        return degenerate < size // 2

    @staticmethod
    def _dominant_char(rows: List[str]) -> str:
        counts: Dict[str, int] = {}
        for row in rows:
            for ch in row:
                if ch in CODE_TO_TERRAIN:
                    counts[ch] = counts.get(ch, 0) + 1
        if not counts:
            return ""
        return max(counts.items(), key=lambda kv: kv[1])[0]

    @staticmethod
    def _procedural_cell(seed: int, wx: int, wy: int, mix: List[Tuple[str, float]]) -> str:
        n = fbm(seed, wx, wy, 24.0, octaves=3) + jitter(seed, wx, wy, 0.06)
        if n < 0.28:
            terr = "water"
        elif n < 0.40:
            terr = "sand"
        else:
            terr = weighted_pick(mix, seed, "t", wx, wy, default="grass")
        return symbol_of(terr)

    @classmethod
    def _procedural_row(cls, seed: int, nx: int, ny: int, j: int, size: int,
                        mix: List[Tuple[str, float]]) -> str:
        return "".join(cls._procedural_cell(seed, nx + i, ny + j, mix) for i in range(size))

    @staticmethod
    def _clamp_int(value, low: int, high: int) -> int:
        try:
            return max(low, min(high, int(value)))
        except (TypeError, ValueError, OverflowError):
            return low

    def find_spawn(self, near_x: int, near_y: int, max_radius: int = 10) -> Tuple[int, int]:
        """Find a passable tile with room to move, so the player is never boxed in."""
        def passable(x: int, y: int) -> bool:
            t = self.tile_at(x, y)
            if is_solid(t["terrain"]):
                return False
            if any(o.get("solid") for o in self.store.objects_at(self.world_id, x, y)):
                return False
            if self.store.npcs_at(self.world_id, x, y):
                return False
            return True

        best = (near_x, near_y)
        for r in range(max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    x, y = near_x + dx, near_y + dy
                    if not passable(x, y):
                        continue
                    exits = sum(1 for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1))
                                if passable(nx, ny))
                    if exits >= 2:
                        return x, y
                    best = (x, y)
        return best

    # ------------------------------------------------------------- view query
    def view_tiles(self, cx: int, cy: int, size: int) -> Dict[Tuple[int, int], dict]:
        x0, y0 = cx - size // 2, cy - size // 2
        self.ensure_area(x0, y0, x0 + size - 1, y0 + size - 1)
        tiles = self.store.list_tiles(self.world_id, x0, y0, x0 + size - 1, y0 + size - 1)
        return {(t["x"], t["y"]): t for t in tiles}
