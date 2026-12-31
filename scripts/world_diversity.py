#!/usr/bin/env python3
"""World style diversity acceptance (F-54).

Generates worlds only (no chunks / player / evolution) for a grid of seeds and
genres, then checks:
  * structured style fields pass code-side validation and glossary bounds
  * no two worlds repeat the old "衰败 + 晶化" motif
  * requested genres are covered with distinct preset tones
  * nation names reuse no shared root characters
  * for ``frontier``: coined jargon roots in nation/race names <= 2

Usage:
  python3 scripts/world_diversity.py --mock --out outputs/world_diversity_mock.json
  python3 scripts/world_diversity.py --config configs/local9931.json \
      --seeds 101,202,303,404,505 --genres frontier,folklore,age_of_sail \
      --out outputs/world_diversity.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pcg.config import load_config  # noqa: E402
from pcg.db import CacheStore, Store  # noqa: E402
from pcg.genres import (  # noqa: E402
    GENRE_KEYS,
    banned_root_hits,
    duplicate_nation_roots,
    get_genre,
    normalize_glossary,
    validate_world_style,
)
from pcg.llm import LLMClient  # noqa: E402
from pcg.world import WorldManager  # noqa: E402


def _fresh(path: str) -> str:
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(path + suf):
            os.remove(path + suf)
    return path


def _parse_list(text: str, cast=str) -> list:
    return [cast(x.strip()) for x in str(text or "").split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="世界风格多样性验收（F-54）")
    p.add_argument("--mock", action="store_true", help="用确定性 Mock 后端")
    p.add_argument("--config", default=None, help="配置文件（如 configs/local9931.json）")
    p.add_argument("--seeds", default="11,22,33,44,55", help="逗号分隔的 seed 列表")
    p.add_argument("--genres", default="frontier,folklore,age_of_sail",
                   help="逗号分隔的题材列表（默认 3 题材 × 5 seed）")
    p.add_argument("--hint", default="", help="附加世界生成提示")
    p.add_argument("--db", default="data/world_diversity.db", help="临时 SQLite 路径")
    p.add_argument("--cache", default=None, help="LLM 缓存路径（覆盖配置）")
    p.add_argument("--out", default="outputs/world_diversity.json", help="报告输出路径")
    p.add_argument("--max-frontier-coined", type=int, default=2,
                   help="frontier 世界国名/族名中允许的自造词根命中上限")
    return p


def run(args) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="[%(levelname)s] %(message)s")
    logger = logging.getLogger("world_diversity")
    seeds = _parse_list(args.seeds, int)
    genres = _parse_list(args.genres, str)
    if not seeds or not genres:
        print("seeds/genres 不能为空", file=sys.stderr)
        return 2
    bad = [g for g in genres if get_genre(g) is None]
    if bad:
        print(f"未知题材：{bad}（可选：{', '.join(GENRE_KEYS)}）", file=sys.stderr)
        return 2

    overrides: Dict[str, Any] = {"game": {"db_path": _fresh(args.db)}}
    if args.mock:
        overrides["llm"] = {"mock": True, "cache": False}
    if args.cache:
        overrides.setdefault("llm", {})["cache_path"] = args.cache
    cfg = load_config(args.config, overrides)
    store = Store(str(cfg["game"]["db_path"]))
    cache = CacheStore(str(cfg["llm"].get("cache_path", "data/llm_cache.db")))
    llm = LLMClient(cfg, store=cache, logger=logger)
    wm = WorldManager(store, llm, cfg, logger=logger)

    worlds: List[Dict[str, Any]] = []
    total = len(seeds) * len(genres)
    idx = 0
    try:
        for genre in genres:
            preset = get_genre(genre)
            for seed in seeds:
                idx += 1
                t0 = time.time()
                row = wm.create(seed=seed, genre=genre, hint=args.hint)
                data = row.get("data") or {}
                nations = store.list_nations(wm.world_id)
                check = {
                    "name": row.get("name", ""),
                    "premise": data.get("premise", ""),
                    "glossary": data.get("glossary"),
                    "touchstones": data.get("touchstones"),
                    "tension": data.get("tension", ""),
                    "player_hook": data.get("player_hook", ""),
                    "nations": [{"name": n["name"], "race": n.get("race", "")}
                                for n in nations],
                }
                issues = validate_world_style(check, preset)
                glossary = normalize_glossary(data.get("glossary"))
                glossary_ok = (1 <= len(glossary) <= 5 and all(
                    0 < len(m) <= 12 for m in glossary.values()))
                nation_hits = banned_root_hits(
                    {"nations": check["nations"]}, preset)
                dup_roots = duplicate_nation_roots(check)
                style_text = "".join([
                    str(row.get("name", "")), str(data.get("premise", "")),
                    str(data.get("tension", "")), str(data.get("player_hook", "")),
                    str(row.get("summary", "")),
                    "".join(str(x) for x in (data.get("touchstones") or [])),
                    "".join(f"{k}{v}" for k, v in glossary.items()),
                    "".join(f"{n['name']}{n.get('race', '')}" for n in nations),
                ])
                decay_crystal = ("衰败" in style_text and
                                 ("晶化" in style_text or "晶" in style_text))
                item = {
                    "genre": genre,
                    "genre_label": preset["label"],
                    "tone": preset["tone"],
                    "seed": seed,
                    "name": row.get("name", ""),
                    "era": row.get("era", ""),
                    "premise": data.get("premise", ""),
                    "tension": data.get("tension", ""),
                    "player_hook": data.get("player_hook", ""),
                    "touchstones": data.get("touchstones", []),
                    "glossary": glossary,
                    "glossary_count": len(glossary),
                    "glossary_bounds_ok": glossary_ok,
                    "nations": [f"{n['name']}({n.get('race', '')})" for n in nations],
                    "nation_banned_root_hits": nation_hits,
                    "duplicate_nation_roots": dup_roots,
                    "validation_issues": issues,
                    "decay_crystal_motif": decay_crystal,
                    "summary": str(row.get("summary", "")),
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                worlds.append(item)
                print(f"[{idx}/{total}] {genre} seed={seed} -> {item['name']} "
                      f"| glossary={len(glossary)} | issues={len(issues)} "
                      f"| {item['elapsed_sec']}s", flush=True)
    finally:
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            cache.close()
        except Exception:  # noqa: BLE001
            pass

    decay_worlds = [w for w in worlds if w["decay_crystal_motif"]]
    all_issues_clear = all(not w["validation_issues"] for w in worlds)
    glossary_all_ok = all(w["glossary_bounds_ok"] for w in worlds)
    dup_all_clear = all(not w["duplicate_nation_roots"] for w in worlds)
    genres_seen = sorted({w["genre"] for w in worlds})
    tones_seen = sorted({w["tone"] for w in worlds})
    frontier_hits = sum(len(w["nation_banned_root_hits"])
                        for w in worlds if w["genre"] == "frontier")
    front_genres = [g for g in genres if g == "frontier"]
    checks = {
        "all_validation_clear": all_issues_clear,
        "glossary_bounds_all_ok": glossary_all_ok,
        "no_duplicate_nation_roots": dup_all_clear,
        "no_repeated_decay_crystal_motif": len(decay_worlds) <= 1,
        "genres_covered": set(genres_seen) == set(genres),
        "tone_coverage_multi_genre": len(tones_seen) == len(set(genres)),
        "frontier_coined_roots_within_limit": (
            frontier_hits <= int(args.max_frontier_coined) if front_genres else True),
    }
    report = {
        "ok": all(checks.values()),
        "backend": "mock" if args.mock else "http",
        "config": args.config,
        "genres": genres,
        "seeds": seeds,
        "count": len(worlds),
        "checks": checks,
        "decay_crystal_worlds": [f"{w['genre']}:{w['seed']}:{w['name']}"
                                 for w in decay_worlds],
        "frontier_coined_root_hits": frontier_hits,
        "genres_seen": genres_seen,
        "tones_seen": tones_seen,
        "llm_stats": dict(llm.stats),
        "worlds": worlds,
    }
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"报告已写入：{out_path}", file=sys.stderr)
    summary = {k: report[k] for k in (
        "ok", "backend", "count", "checks", "decay_crystal_worlds",
        "frontier_coined_root_hits", "genres_seen", "tones_seen", "llm_stats")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
