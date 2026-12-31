#!/usr/bin/env python3
"""Real-backend native tool-calling smoke test (F-44).

Seeds a deterministic mock world (fast, no real worldgen), then swaps in the
real HTTP backend for action / evolve / dialogue / narrate / story calls and
verifies that tool calls actually arrive and pass ToolBox validation.

Usage: python3 scripts/smoke_tools.py [--config configs/local9931.json] [--seed 31]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pcg.config import load_config  # noqa: E402
from pcg.db import CacheStore  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.llm import LLMClient  # noqa: E402
from pcg.world import LOD_CHUNK  # noqa: E402


def fresh(path: str) -> str:
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(path + suf):
            os.remove(path + suf)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "local9931.json"))
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "smoke_tools.db"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "smoke_tools_cache.db"))
    args = ap.parse_args()

    real_cfg = load_config(args.config)
    mock_cfg = load_config(None, {
        "llm": {"mock": True, "cache": False, "cache_path": fresh(args.cache + ".mock")},
        "game": {"db_path": fresh(args.db)},
        "evolution": {"enabled": False},
    })
    g = Game(mock_cfg)
    g.auto_story = False
    g.new_world(seed=args.seed)

    cache = CacheStore(fresh(args.cache))
    real = LLMClient(real_cfg, store=cache, logger=g.logger)
    g.llm = real
    g.actions.llm = real
    g.evolution.llm = real
    g.narrator.llm = real

    out = {"backend": real.backend_name, "native_tools": real.native_tools, "steps": {}}
    ok = True
    try:
        # 1) action: build a shaft with parallel tools
        prog = g.actions.resolve(g.player, "我用镐在脚下挖一口通往地底的竖井")
        out["steps"]["action"] = {
            "feasible": bool(prog.get("feasible")),
            "effects": [e.get("op") for e in (prog.get("effects") or [])],
            "patches": [p.get("kind") for p in (prog.get("patches") or [])],
            "narrative": str(prog.get("narrative") or "")[:120],
            "tool_calls": int(prog.get("tool_calls") or 0),
        }
        if not prog.get("feasible") or not (prog.get("effects") or prog.get("patches")):
            ok = False

        # 2) evolution: one chunk step
        node = (g.store.get_node(g.world_id, LOD_CHUNK, (g.player.x // 16) * 16,
                                 (g.player.y // 16) * 16)
                or g.store.nodes_of_lod(g.world_id, LOD_CHUNK)[0])
        calls_before = int(g.llm.stats.get("tool_calls", 0))
        old_summary = str(node.get("summary") or "")
        created = g.evolution.evolve_scope(3, node, 12, g.player.x, g.player.y,
                                           elapsed_hours=6)
        after = g.store.get_node(g.world_id, LOD_CHUNK, node["x"], node["y"])
        evolve_calls = int(g.llm.stats.get("tool_calls", 0)) - calls_before
        out["steps"]["evolve"] = {
            "summary": str(after.get("summary") or "")[:120],
            "summary_changed": str(after.get("summary") or "") != old_summary,
            "events": len(created),
            "failures": list(g.evolution.failures[-4:]),
            "tool_calls_delta": evolve_calls,
        }
        if not str(after.get("summary") or "").strip() or evolve_calls < 1:
            ok = False

        # 3) dialogue: talk to the nearest NPC
        npcs = g.store.list_npcs(g.world_id)
        if npcs:
            res = g.narrator.talk(g.player, npcs[0], "你好，附近有什么值得留意的事？")
            out["steps"]["dialogue"] = {
                "reply": str(res.get("reply") or "")[:120],
                "mood": res.get("mood"),
                "action": res.get("action"),
            }
            if not str(res.get("reply") or "").strip():
                ok = False

        # 4) narration: narrate up to 3 pending engine facts
        g.narrator.narrate_pending(limit=3)
        pend = g.store.pending_events(g.world_id, limit=5)
        out["steps"]["narrate"] = {"pending_left": len(pend)}

        # 5) story: propose a quest
        quest = g.narrator.maybe_new_story(g.player, force=True)
        out["steps"]["story"] = {
            "title": (quest or {}).get("title", ""),
            "refs": ((quest or {}).get("data") or {}).get("refs", []),
        }
        if not quest or not str(quest.get("title") or "").strip():
            ok = False

        out["stats"] = dict(g.llm.stats)
        out["audit_tail"] = g.toolbox.audit_snapshot(25)
        out["ok"] = ok
    finally:
        g.close()
        cache.close()

    report = os.path.join(ROOT, "outputs", "smoke_tools.json")
    with open(report, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"report={report}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
