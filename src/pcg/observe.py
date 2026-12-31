"""Machine-readable observation and consistency auditing for a world.

This module is the brain behind ``scripts/harness.py``: an agent (or a
regression script) should never have to scrape Chinese terminal prose to know
what happened.  ``observe_world`` returns a structured snapshot of the player,
nearby entities, world bible, runtime patches and recent events;
``audit_world`` runs deterministic invariants (plus an optional LLM read of the
archive) and returns a JSON-serialisable contradiction list with counts.

No code in this module mutates the database.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import prompts
from .genres import normalize_glossary
from .rules import DEFAULTS
from .tokens import english_words as _english_words
from .sim import (
    COND_LABELS,
    condition_label,
    derive_mood,
    mood_label,
    normalize_mood,
    sim_state,
)
from .terrain import is_solid
from .world import _OBJ_SOLID

SEVERITIES = ("high", "medium", "low")
_SEV_RANK = {"low": 0, "medium": 1, "high": 2}
_DAY_RE = re.compile(r"第\s*(\d+)\s*天")
_REWRITE_CUES = ("再次", "又一次", "又重新", "又变得", "又恢复", "又出现", "此前", "之前曾", "重新", "恢复")
_SIM_ACTIONS = {"collapsed", "recovered", "demoralized", "ate", "foraged",
                "enraged", "calmed", "slept"}
_GENERIC_ABOUT = {"玩家", "旅人", "你", "自己", "我", "此地", "这里", "世界", "众人",
                  "所有人", "村子", "村庄", "城镇", "这片土地"}


def _loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError, OverflowError):
        return default


def _row_dict(row: Any) -> Dict[str, Any]:
    return dict(row) if row is not None else {}


def _player_view(p: Optional[dict]) -> Optional[dict]:
    if not p:
        return None
    keys = ("name", "x", "y", "hp", "hp_max", "atk", "def", "level", "xp", "gold")
    return {k: p.get(k) for k in keys}


def _npc_view(npc: dict, tick: int, rules) -> dict:
    sim = sim_state(npc)
    hp, hp_max = int(npc.get("hp") or 0), int(npc.get("hp_max") or 0)
    override_hours = int(rules.get("mood_override_hours", 12))
    derived = derive_mood(sim, hp, hp_max, tick, override_hours)
    cond = str(sim.get("condition") or "")
    return {
        "id": npc.get("id"),
        "name": npc.get("name", ""),
        "race": npc.get("race", ""),
        "role": npc.get("role", ""),
        "faction": npc.get("faction", ""),
        "mood": npc.get("mood", ""),
        "mood_label": mood_label(npc.get("mood")),
        "status": npc.get("status", ""),
        "personality": npc.get("personality", ""),
        "appearance": npc.get("appearance", ""),
        "hp": hp,
        "hp_max": hp_max,
        "hostile": int(npc.get("hostile") or 0),
        "alive": int(npc.get("alive", 1)),
        "x": npc.get("x"),
        "y": npc.get("y"),
        "sim": {
            "hunger": round(float(sim.get("hunger", 0)), 1),
            "fatigue": round(float(sim.get("fatigue", 0)), 1),
            "anger": round(float(sim.get("anger", 0)), 1),
            "morale": round(float(sim.get("morale", 0)), 1),
            "condition": cond,
            "condition_label": COND_LABELS.get(cond, condition_label(cond)),
            "derived_mood": derived,
            "derived_mood_label": mood_label(derived),
        },
    }


def _object_view(o: dict) -> dict:
    keys = ("id", "name", "kind", "desc", "x", "y", "solid", "alive", "hp", "hp_max")
    out = {k: o.get(k) for k in keys}
    out["created_tick"] = o.get("created_tick", 0)
    out["updated_tick"] = o.get("updated_tick", 0)
    return out


def _event_view(e: dict) -> dict:
    return {
        "id": e.get("id"),
        "tick": e.get("tick"),
        "lod": e.get("lod"),
        "x": e.get("x"),
        "y": e.get("y"),
        "kind": e.get("kind"),
        "source": e.get("source"),
        "summary": e.get("summary", ""),
        "data": e.get("data") or {},
    }


def observe_world(game, radius: int = 8, event_limit: int = 15,
                  npc_limit: int = 40, object_limit: int = 80) -> dict:
    """Build a structured snapshot of the current world around the player."""
    store, wid, tick = game.store, game.world_id, game.tick()
    world = store.get_world(wid) or {}
    player = store.get_player(wid)
    px = int(player["x"]) if player else 0
    py = int(player["y"]) if player else 0

    npcs = store.npcs_near(wid, px, py, radius, alive_only=False, limit=npc_limit)
    objects = store.objects_near(wid, px, py, radius, alive_only=False, limit=object_limit)
    tiles = store.list_tiles(wid, px - radius, py - radius, px + radius, py + radius)
    tile_views = []
    for t in tiles:
        data = _loads(t.get("data_json"), {}) if isinstance(t, dict) else {}
        if not data and isinstance(t, dict):
            data = t.get("data") or {}
        tile_views.append({
            "x": t["x"], "y": t["y"],
            "terrain": t.get("terrain", ""),
            "name": t.get("name", ""),
            "desc": t.get("desc", ""),
            "detail": data.get("detail", ""),
            "biome": t.get("biome", ""),
            "explored": int(t.get("explored") or 0),
            "updated_tick": t.get("updated_tick", 0),
        })

    # events: local happenings + latest world-level ones, newest first
    ev_map: Dict[int, dict] = {}
    for e in store.events_for_player(wid, px, py, radius + 4, limit=event_limit):
        ev_map[e["id"]] = e
    for e in store.recent_events(wid, limit=max(4, event_limit // 2)):
        ev_map.setdefault(e["id"], e)
    events = sorted(ev_map.values(), key=lambda x: (x.get("tick", 0), x.get("id", 0)),
                    reverse=True)[:event_limit]
    pending = store.pending_events(wid, limit=50)

    story = store.current_story(wid)
    quest = None
    if story:
        quest = {
            "id": story.get("id"),
            "title": story.get("title", ""),
            "summary": story.get("summary", ""),
            "state": story.get("state", ""),
            "tick": story.get("tick", 0),
            "data": story.get("data") or {},
        }

    rules = game.rules
    patches = []
    for row in store.list_patches(wid, enabled_only=False):
        p = dict(row)
        p["value"] = _loads(p.pop("value_json", ""), None)
        patches.append(p)
    actions = []
    for a in store.list_actions(wid):
        actions.append({
            "id": a.get("id"),
            "name": a.get("name"),
            "title": a.get("title"),
            "description": a.get("description"),
            "uses": a.get("uses", 0),
            "spec": a.get("spec") or {},
        })

    changed_rules = {}
    for key, val in getattr(rules, "rules", {}).items():
        if DEFAULTS.get(key) != val:
            changed_rules[key] = {"value": val, "default": DEFAULTS.get(key)}

    data = world.get("data") or {}
    nations = [{"name": n.get("name", ""), "race": n.get("race", ""),
                "gov": n.get("gov", "")} for n in store.list_nations(wid)]
    llm_stats = dict(getattr(game.llm, "stats", {}) or {})

    return {
        "world": {
            "id": wid,
            "name": world.get("name", ""),
            "era": world.get("era", ""),
            "summary": world.get("summary", ""),
            "seed": world.get("seed"),
            "premise": prompts.world_field(world, "premise", ""),
            "magic": prompts.world_field(world, "magic_system", ""),
            "tech": prompts.world_field(world, "tech_baseline", ""),
            "genre": prompts.world_field(world, "genre", ""),
            "nations": nations,
        },
        "backend": getattr(game.llm, "backend_name", ""),
        "tick": tick,
        "day": tick // 24 + 1,
        "hour": tick % 24,
        "player": _player_view(player),
        "view_radius": radius,
        "quest": quest,
        "nearby": {
            "npcs": [_npc_view(n, tick, rules) for n in npcs],
            "objects": [_object_view(o) for o in objects],
            "tiles": tile_views,
        },
        "events": [_event_view(e) for e in events],
        "pending_events": len(pending),
        "rules": {
            "changed": changed_rules,
            "describe": rules.describe() if hasattr(rules, "describe") else [],
            "failures": list(dict.fromkeys(
                list(getattr(rules, "failures", []) or [])
                + list(getattr(rules, "patch_failures", []) or []))),
        },
        "patches": patches,
        "actions": actions,
        "llm": {
            "backend": getattr(game.llm, "backend_name", ""),
            "stats": llm_stats,
        },
    }


# --------------------------------------------------------------------- audit

def _finding(category: str, severity: str, check: str, where: str, issue: str,
             evidence: str, source: str = "deterministic") -> dict:
    return {
        "category": category,
        "severity": severity,
        "check": check,
        "where": where,
        "issue": issue,
        "evidence": evidence,
        "source": source,
    }


def _baseline_present(desc: str, state: Dict[str, Any]) -> bool:
    if "原为" in desc or "旧貌" in desc:
        return True
    for key in ("baseline", "prev_desc", "before", "prev_status"):
        if state.get(key):
            return True
    return False


def _read_all(store, wid: int) -> Dict[str, List[dict]]:
    """Load world-wide rows needed by the deterministic checks."""
    def rows(sql: str, params: Tuple[Any, ...]) -> List[dict]:
        return [dict(r) for r in store.conn.execute(sql, params).fetchall()]

    events = rows("SELECT * FROM events WHERE world_id=? ORDER BY id", (wid,))
    for e in events:
        e["data"] = _loads(e.get("data_json"), {})
    tiles_rows = rows("SELECT * FROM tiles WHERE world_id=?", (wid,))
    for t in tiles_rows:
        t["data"] = _loads(t.get("data_json"), {})
    stories = rows("SELECT * FROM story WHERE world_id=? ORDER BY id", (wid,))
    for s in stories:
        s["data"] = _loads(s.get("data_json"), {})
    memory = rows("SELECT * FROM npc_memory WHERE world_id=? ORDER BY id", (wid,))
    return {
        "events": events,
        "tiles": tiles_rows,
        "stories": stories,
        "memory": memory,
        "relations": rows("SELECT * FROM relations WHERE world_id=? ORDER BY id", (wid,)),
    }


def audit_deterministic(game) -> List[dict]:
    store, wid, tick = game.store, game.world_id, game.tick()
    data = _read_all(store, wid)
    npcs = store.list_npcs(wid, alive_only=False)
    objects = store.list_objects(wid, alive_only=False, limit=5000)
    nations = store.list_nations(wid)
    player = store.get_player(wid) or {}
    out: List[dict] = []
    seen: set = set()

    def add(cat, sev, check, where, issue, evidence):
        key = (check, where, issue)
        if key in seen:
            return
        seen.add(key)
        out.append(_finding(cat, sev, check, where, issue, evidence))

    # ---- 1. event stream integrity ------------------------------------
    events = sorted(data["events"], key=lambda e: (int(e.get("tick") or 0), int(e.get("id") or 0)))
    collapse_state: Dict[str, str] = {}
    died: Dict[str, int] = {}
    died_names: Dict[str, int] = {}
    for e in events:
        d = e.get("data") or {}
        action = str(d.get("action") or "")
        actor = str(d.get("actor") or d.get("name") or "")
        etick = int(e.get("tick") or 0)
        if etick < 0 or etick > tick:
            add("A", "medium", "event_time_out_of_range", f"event#{e['id']}",
                f"事件时间 {etick} 越界（世界当前 tick={tick}）",
                f"第{etick // 24 + 1}天 {e.get('summary', '')[:50]}")
        if action == "collapsed" and actor:
            if collapse_state.get(actor) == "collapsed":
                add("A", "high", "duplicate_collapse", actor,
                    "同一人物连续倒下两次，中间没有恢复",
                    f"tick {etick} 再次 collapsed")
            collapse_state[actor] = "collapsed"
        elif action in ("recovered", "woke", "rested") and actor:
            collapse_state[actor] = "awake"
        elif action == "died" and actor:
            if actor in died:
                add("A", "high", "duplicate_died", actor,
                    "同一人物死亡事件出现了多次", f"tick {etick} 再次 died")
            died[actor] = etick
        # resurrections: an npc that has a died fact must not later act again
        if action in _SIM_ACTIONS and actor and actor in died and etick > died[actor]:
            add("A", "high", "activity_after_death", actor,
                f"人物在 tick {died[actor]} 被记录死亡后，tick {etick} 仍在行动（{action}）",
                f"事件 #{e['id']} {e.get('summary', '')[:50]}")

    # ---- 2. time wording bounds ("第N天" beyond current day) ------------
    day_now = tick // 24 + 1
    for e in events:
        txt = str(e.get("summary") or "")
        for m in _DAY_RE.finditer(txt):
            n = int(m.group(1))
            if n > day_now + 1:
                add("C", "medium", "time_wording_out_of_range", f"event#{e['id']}",
                    f"事件文本提到第{n}天，但世界才到第{day_now}天",
                    txt[:70])
    for s in data["stories"]:
        txt = f"{s.get('title', '')} {s.get('summary', '')}"
        for m in _DAY_RE.finditer(txt):
            n = int(m.group(1))
            if n > day_now + 1:
                add("C", "medium", "time_wording_out_of_range", f"story#{s['id']}",
                    f"任务线提到第{n}天，但世界才到第{day_now}天", txt[:70])

    # ---- 3. NPC invariants ---------------------------------------------
    tiles = {(int(t["x"]), int(t["y"])): t for t in data["tiles"]}
    alive_objects = [o for o in objects if o.get("alive", 1)]
    solid_by_pos: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for o in alive_objects:
        if int(o.get("solid") or 0):
            solid_by_pos[(int(o["x"]), int(o["y"]))].append(o)
    alive_npcs = [n for n in npcs if n.get("alive", 1)]
    occ: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for n in alive_npcs:
        occ[(int(n["x"]), int(n["y"]))].append(n)

    valid_conditions = set(COND_LABELS)
    for n in npcs:
        name = n.get("name", "?")
        hp, hp_max = int(n.get("hp") or 0), int(n.get("hp_max") or 0)
        alive = int(n.get("alive", 1))
        if alive and hp <= 0:
            add("A", "high", "npc_dead_with_hp", name,
                "存活人物的 HP 为 0", f"hp={hp} alive={alive}")
        if hp > hp_max and hp_max > 0:
            add("A", "medium", "npc_hp_over_max", name,
                f"HP {hp} 超过上限 {hp_max}", f"hp={hp} hp_max={hp_max}")
        if not alive and hp > 0:
            add("A", "low", "npc_corpse_with_hp", name,
                "已死亡人物仍留有正数 HP", f"hp={hp} alive={alive}")
        raw_mood = n.get("mood")
        if raw_mood not in (None, "") and normalize_mood(raw_mood) is None:
            add("A", "medium", "invalid_mood", name,
                f"情绪值「{raw_mood}」不在情绪表内，无法正确显示",
                f"stored mood={raw_mood}")
        sim = (n.get("state") or {}).get("sim") or {}
        cond = sim.get("condition")
        if cond and cond not in valid_conditions:
            add("A", "low", "invalid_condition", name,
                f"状态值「{cond}」不是已知条件", f"condition={cond}")
        status = str(n.get("status") or "")
        if any(cue in status for cue in _REWRITE_CUES) and \
                not _baseline_present(status, n.get("state") or {}):
            add("C", "medium", "unsupported_rewrite", name,
                "人物处境使用了「此前/又/再次」等改写措辞，但没有旧状态基线",
                status[:80])
        if not alive:
            continue
        x, y = int(n["x"]), int(n["y"])
        t = tiles.get((x, y))
        if t and is_solid(t.get("terrain", "")):
            add("A", "high", "npc_on_solid_terrain", name,
                f"人物站在不可通行的地形「{t.get('terrain')}」上", f"({x},{y})")
        if (x, y) in solid_by_pos:
            names = "、".join(o.get("name", "?") for o in solid_by_pos[(x, y)])
            add("A", "high", "npc_on_solid_object", name,
                f"人物与实心物体（{names}）重叠在同一格", f"({x},{y})")
        if player and (x, y) == (int(player.get("x", -1)), int(player.get("y", -2))):
            add("A", "medium", "npc_on_player", name,
                "人物与玩家重叠在同一格", f"({x},{y})")
        if len(occ[(x, y)]) > 1:
            others = "、".join(o["name"] for o in occ[(x, y)] if o["id"] != n["id"])
            add("A", "medium", "npc_overlap", name,
                f"多名存活人物重叠在同一格（还与 {others}）", f"({x},{y})")

    # duplicate alive names
    by_name: Dict[str, List[dict]] = defaultdict(list)
    for n in alive_npcs:
        by_name[n.get("name", "")].append(n)
    for name, group in by_name.items():
        if name and len(group) > 1:
            add("A", "medium", "duplicate_npc_name", name,
                f"存活的同名人物有 {len(group)} 个", f"ids={[g['id'] for g in group]}")

    # ---- 4. object invariants ------------------------------------------
    for o in objects:
        if not o.get("alive", 1):
            continue
        name = o.get("name", "?")
        x, y = int(o["x"]), int(o["y"])
        if (x, y) not in tiles:
            add("A", "medium", "object_without_tile", name,
                "存活物体位于尚未生成/落库的格子", f"({x},{y}) kind={o.get('kind')}")
        kind = o.get("kind", "")
        expect = _OBJ_SOLID.get(kind)
        if expect is not None and int(o.get("solid") or 0) != int(expect):
            add("A", "medium", "object_solid_mismatch", name,
                f"物体 kind={kind} 应为 solid={expect}，实际为 {o.get('solid')}",
                f"id={o['id']} @({x},{y})")
        hp, hp_max = int(o.get("hp") or 0), int(o.get("hp_max") or 0)
        if hp_max > 0 and hp > hp_max:
            add("A", "low", "object_hp_over_max", name,
                f"物体 HP {hp} 超过上限 {hp_max}", f"id={o['id']}")
        desc = str(o.get("desc") or "")
        state = o.get("state") or {}
        if any(cue in desc for cue in _REWRITE_CUES) and not _baseline_present(desc, state):
            add("C", "medium", "unsupported_rewrite", name,
                "物体描述使用了「此前/又/再次」等改写措辞，但没有旧貌基线",
                desc[:80])

    for t in data["tiles"]:
        desc = str(t.get("desc") or "")
        detail = str((t.get("data") or {}).get("detail") or "")
        if any(cue in desc or cue in detail for cue in _REWRITE_CUES) and \
                "原为" not in desc and "旧貌" not in desc:
            add("C", "medium", "unsupported_rewrite", f"tile({t['x']},{t['y']})",
                "格子描述使用了改写措辞但没有旧貌基线", (desc or detail)[:80])

    # ---- 5. relation / memory / story ghosts ---------------------------
    npc_names = {n.get("name") for n in npcs}
    nation_names = {n.get("name") for n in nations}
    object_names = {o.get("name") for o in objects}
    player_names = {str(player.get("name") or "旅人"), "旅人", "玩家", "你"}
    node_names = {r["name"] for r in store.conn.execute(
        "SELECT name FROM nodes WHERE world_id=? AND name<>''", (wid,)).fetchall()}
    world_row = store.get_world(wid) or {}
    glossary = normalize_glossary((world_row.get("data") or {}).get("glossary"))
    place_names = {term for term in glossary if len(term) >= 2}
    for r in data["relations"]:
        for kind, name in ((r.get("a_kind"), r.get("a_name")),
                           (r.get("b_kind"), r.get("b_name"))):
            if kind == "npc" and name not in npc_names:
                add("B", "high", "ghost_relation", str(name),
                    f"关系边指向不存在的人物「{name}」",
                    f"#{r['id']} {r.get('a_name')} --{r.get('kind')}--> {r.get('b_name')}")
            elif kind == "nation" and name not in nation_names:
                add("B", "high", "ghost_relation", str(name),
                    f"关系边指向不存在的国家「{name}」",
                    f"#{r['id']} {r.get('a_name')} --{r.get('kind')}--> {r.get('b_name')}")
    npc_ids = {n.get("id") for n in npcs}
    known_about = npc_names | nation_names | object_names | player_names | node_names | \
        place_names | {s.get("title", "") for s in data["stories"]}
    ghost_about = 0
    for m in data["memory"]:
        if m.get("npc_id") not in npc_ids:
            add("B", "high", "ghost_memory", f"memory#{m['id']}",
                f"记忆属于不存在的人物 id={m.get('npc_id')}", str(m.get("text", ""))[:60])
            continue
        about = str(m.get("about") or "").strip()
        if about and about not in _GENERIC_ABOUT and about not in known_about:
            ghost_about += 1
            if ghost_about <= 15:
                add("B", "low", "ghost_memory_about", f"memory#{m['id']}",
                    f"记忆的 about「{about}」找不到对应实体", str(m.get("text", ""))[:60])
    for s in data["stories"]:
        sd = s.get("data") or {}
        refs = sd.get("refs")
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if isinstance(ref, str):
                kind, name = "", ref
            elif isinstance(ref, dict):
                kind, name = str(ref.get("kind") or ""), str(ref.get("name") or "")
            else:
                continue
            if not name:
                continue
            ok = name in (npc_names | nation_names | object_names | node_names |
                          place_names | {s.get("title", "")})
            if kind == "npc":
                ok = name in npc_names
            elif kind == "nation":
                ok = name in nation_names
            if not ok:
                add("B", "high", "ghost_story_ref", f"story#{s['id']}",
                    f"任务线引用了不存在的实体「{name}」({kind or 'any'})",
                    str(s.get("title", ""))[:60])

    # ---- 6. language leak ----------------------------------------------
    leaks = 0
    max_leaks = 40

    def scan(where: str, field: str, text: Any):
        nonlocal leaks
        if leaks >= max_leaks:
            return
        hits = _english_words(str(text or ""))
        if hits:
            leaks += 1
            add("C", "medium", "english_leak", where,
                f"{field} 夹带英文单词：{'、'.join(hits[:4])}", str(text)[:80])

    for t in data["tiles"]:
        where = f"tile({t['x']},{t['y']})"
        scan(where, "格子名", t.get("name"))
        scan(where, "地貌描述", t.get("desc"))
        scan(where, "细节描述", (t.get("data") or {}).get("detail"))
    for o in objects[:1200]:
        scan(f"object#{o['id']}", "物体描述", o.get("desc"))
        scan(f"object#{o['id']}", "物体名", o.get("name"))
    for n in npcs[:400]:
        scan(f"npc#{n['id']}", "状态", n.get("status"))
        scan(f"npc#{n['id']}", "性格", n.get("personality"))
        scan(f"npc#{n['id']}", "外貌", n.get("appearance"))
        scan(f"npc#{n['id']}", "名字", n.get("name"))
    for e in data["events"][-600:]:
        scan(f"event#{e['id']}", "事件记述", e.get("summary"))
        ed = e.get("data") or {}
        for key in ("reason", "note"):
            if isinstance(ed.get(key), str) and ed.get(key):
                scan(f"event#{e['id']}", f"事件理由({key})", ed.get(key))
    for s in data["stories"][-50:]:
        scan(f"story#{s['id']}", "任务标题", s.get("title"))
        scan(f"story#{s['id']}", "任务概要", s.get("summary"))
        sd = s.get("data") or {}
        for key, label in (("objective", "任务目标"), ("stakes", "任务利害"),
                           ("hint", "任务提示")):
            if isinstance(sd.get(key), str) and sd.get(key):
                scan(f"story#{s['id']}", label, sd.get(key))
    for r in data["relations"][:300]:
        scan(f"relation#{r['id']}", "关系备注", r.get("note"))
    for m in data["memory"][:1200]:
        mem_text = str(m.get("text") or "")
        # engine-authored memories are structured facts (action=...), not prose
        if not mem_text.startswith("action="):
            scan(f"memory#{m['id']}", "记忆内容", mem_text)
        mem_about = str(m.get("about") or "")
        if mem_about and mem_about != str(player.get("name") or ""):
            scan(f"memory#{m['id']}", "记忆对象", mem_about)
    world_row = store.get_world(wid) or {}
    wd = world_row.get("data") or {}
    scan("world", "世界名", world_row.get("name"))
    scan("world", "纪元", world_row.get("era"))
    scan("world", "世界概要", world_row.get("summary"))
    for key, label in (("premise", "世界前提"), ("tension", "世界张力"),
                       ("player_hook", "玩家钩子"), ("cosmology", "宇宙观"),
                       ("magic_system", "魔法体系"), ("tech_baseline", "技术基线"),
                       ("summary", "世界概要")):
        if isinstance(wd.get(key), str) and wd.get(key):
            scan("world", label, wd.get(key))
    glossary = wd.get("glossary")
    if isinstance(glossary, dict):
        for term, meaning in list(glossary.items())[:80]:
            scan("world", "专名", term)
            scan("world", "专名释义", meaning)
    touchstones = wd.get("touchstones")
    if isinstance(touchstones, (list, tuple)):
        for i, item in enumerate(touchstones[:30]):
            scan("world", f"熟悉锚点[{i}]", item)
    for n in nations[:100]:
        where = f"nation#{n['id']}"
        scan(where, "国名", n.get("name"))
        for key, label in (("race", "主要民族"), ("gov", "政体"),
                           ("tech", "技术水平"), ("magic", "魔法体系"),
                           ("summary", "国家概要")):
            if isinstance(n.get(key), str) and n.get(key):
                scan(where, label, n.get(key))
        res = n.get("resources")
        if isinstance(res, (list, tuple)):
            for i, item in enumerate(res[:12]):
                scan(where, f"物产[{i}]", item)
    try:
        node_rows = [dict(r) for r in store.conn.execute(
            "SELECT id, lod, name, summary, data_json FROM nodes WHERE world_id=?",
            (wid,)).fetchall()]
    except Exception:  # noqa: BLE001
        node_rows = []
    for nd in node_rows[:600]:
        where = f"node#{nd['id']}(lod{nd['lod']})"
        scan(where, "节点名", nd.get("name"))
        scan(where, "节点概要", nd.get("summary"))
        ndata = _loads(nd.get("data_json"), {})
        if not isinstance(ndata, dict):
            continue
        for key in ("hazards", "cultures", "nations_present", "resources"):
            vals = ndata.get(key)
            if isinstance(vals, (list, tuple)):
                for i, item in enumerate(vals[:8]):
                    if isinstance(item, str):
                        scan(where, f"{key}[{i}]", item)
        feats = ndata.get("features")
        if isinstance(feats, (list, tuple)):
            for i, ft in enumerate(feats[:8]):
                if isinstance(ft, dict):
                    scan(where, f"地貌特征[{i}].name", ft.get("name"))
                    scan(where, f"地貌特征[{i}].desc", ft.get("desc"))
    try:
        talk_rows = [dict(r) for r in store.conn.execute(
            "SELECT tick, content FROM dialogue WHERE world_id=? AND role='npc' "
            "ORDER BY id DESC LIMIT 200", (wid,)).fetchall()]
    except Exception:  # noqa: BLE001
        talk_rows = []
    for i, row in enumerate(talk_rows):
        scan(f"dialogue#{i}", "NPC 台词", row.get("content"))

    return out


def build_archive_material(game, max_objects: int = 50, max_events: int = 80) -> str:
    """Compact world-wide archive text for the LLM consistency auditor."""
    store, wid = game.store, game.world_id
    parts: List[str] = [
        "说明：物体被摧毁后会保留为「残迹」（软删除，用于追溯历史）；"
        "标注 [已毁，仅存残迹] 表示它已不存在，与「被毁」事件一致，不算矛盾。"
    ]
    parts.append("\n## 物体（最多 %d 条）" % max_objects)
    for o in store.list_objects(wid, alive_only=False, limit=max_objects):
        tag = "[已毁，仅存残迹]" if not o.get("alive", 1) else "[完好]"
        parts.append(f"- #{o['id']} {tag} {o.get('name')}({o.get('kind')}) "
                     f"@({o.get('x')},{o.get('y')}) HP{o.get('hp')} "
                     f"tick{o.get('updated_tick')}：{(o.get('desc') or '')[:70]}")
    parts.append("\n## 人物与其长期记忆")
    for n in store.list_npcs(wid, alive_only=False)[:40]:
        tag = "" if n.get("alive", 1) else "[已故] "
        parts.append(f"- {tag}{n.get('name')}（{n.get('race', '')}/{n.get('role', '')}，"
                     f"{mood_label(n.get('mood')) or n.get('mood', '')}，HP {n.get('hp')}/"
                     f"{n.get('hp_max')}）状态：{n.get('status', '')[:40]}")
        for m in store.npc_memories(n["id"], limit=5):
            parts.append(f"    · [{m.get('kind')}] "
                         f"{prompts.engine_memory_to_chinese(str(m.get('text') or ''))[:70]}")
    parts.append("\n## 事件流水（按时间）")
    for e in sorted(store.recent_events(wid, limit=max_events), key=lambda x: x["tick"]):
        lod = {0: "世界", 1: "区域", 2: "子区域", 3: "地块"}.get(e.get("lod"), "?")
        body = (e.get("summary") or "").strip()
        if not body:
            body = re.sub(r"^第\d+天\d{2}时\s*", "", prompts.fact_to_chinese(e))
        parts.append(f"- 第{int(e.get('tick', 0)) // 24 + 1}天[{lod}] {body[:90]}")
    parts.append("\n## 关系图")
    for r in store.list_relations(wid, limit=60):
        parts.append(f"- {r['a_name']} --{r['kind']}({r['value']})--> {r['b_name']}"
                     f"：{(r.get('note') or '')[:40]}")
    parts.append("\n## 任务线（旧 -> 新）")
    for s in reversed(store.story_history(wid, limit=12)):
        parts.append(f"- [{s['state']}] {s['title']}：{(s.get('summary') or '')[:80]}")
    parts.append("\n## 对话摘录（部分）")
    for d in store.conn.execute(
            "SELECT tick, role, content FROM dialogue WHERE world_id=? ORDER BY id DESC LIMIT 30",
            (wid,)):
        parts.append(f"- 第{int(d['tick'] or 0) // 24 + 1}天 {d['role']}: "
                     f"{(d['content'] or '')[:70]}")
    return "\n".join(parts)


def audit_with_llm(game, seed: int = 1234) -> dict:
    """Ask the model to read the archive for semantic contradictions."""
    material = build_archive_material(game)
    msgs = prompts.build(game.wm.world_bible(), prompts.audit_task(seed, material))
    data = game.llm.json(msgs, task="audit", max_tokens=1200, temperature=0.2, default={})
    if not isinstance(data, dict):
        data = {}
    verdict = str(data.get("verdict") or "")
    raw = data.get("contradictions")
    findings: List[dict] = []
    if isinstance(raw, list):
        for c in raw[:30]:
            if not isinstance(c, dict):
                continue
            sev = str(c.get("severity") or "medium").lower()
            if sev not in SEVERITIES:
                sev = "medium"
            findings.append(_finding(
                category=str(c.get("category") or "C")[:2],
                severity=sev,
                check="llm_audit",
                where=str(c.get("where") or "")[:120],
                issue=str(c.get("issue") or "")[:300],
                evidence=str(c.get("evidence") or "")[:300],
                source="llm",
            ))
    return {"verdict": verdict, "contradictions": findings}


def count_findings(findings: Iterable[dict]) -> Dict[str, int]:
    counts = {"high": 0, "medium": 0, "low": 0, "total": 0}
    for f in findings:
        sev = f.get("severity", "medium")
        counts[sev] = counts.get(sev, 0) + 1
        counts["total"] += 1
    return counts


def exceeds_threshold(counts: Dict[str, int], fail_on: str = "medium") -> bool:
    rank = _SEV_RANK.get(fail_on, 1)
    for sev, n in counts.items():
        if sev in _SEV_RANK and n > 0 and _SEV_RANK[sev] >= rank:
            return True
    return False


def audit_world(game, use_llm: bool = False, seed: int = 1234) -> dict:
    """Run deterministic invariants (+ optional LLM audit)."""
    findings = audit_deterministic(game)
    llm_info: Dict[str, Any] = {"ran": False, "verdict": "", "contradictions": 0}
    if use_llm:
        res = audit_with_llm(game, seed=seed)
        llm_findings = res.get("contradictions") or []
        findings.extend(llm_findings)
        llm_info = {"ran": True, "verdict": res.get("verdict", ""),
                    "contradictions": len(llm_findings)}
    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (order.get(f.get("severity"), 3), f.get("check", "")))
    counts = count_findings(findings)
    world = game.store.get_world(game.world_id) or {}
    return {
        "world_id": game.world_id,
        "world": world.get("name", ""),
        "tick": game.tick(),
        "backend": getattr(game.llm, "backend_name", ""),
        "counts": counts,
        "contradictions": findings,
        "llm": llm_info,
    }
