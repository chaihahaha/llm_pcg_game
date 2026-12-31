#!/usr/bin/env python3
"""Agent-friendly headless harness for the LLM-PCG game.

Every subcommand speaks JSON (JSON Lines for ``repl``/``script``) so a player
agent, a test script, or another program can drive the game without scraping
the Chinese terminal UI.

    python3 scripts/harness.py new --db data/harness.db --seed 7 --mock
    python3 scripts/harness.py repl --db data/harness.db --mock \
        --script scripts/demo.txt
    python3 scripts/harness.py script scripts/demo.txt --db data/harness.db --mock
    python3 scripts/harness.py observe --db data/harness.db --radius 8 --mock
    python3 scripts/harness.py audit --db data/harness.db --llm --fail-on medium

The harness never modifies AGENTS.md; see docs/HARNESS.md for the protocol.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, TextIO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pcg import prompts  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.observe import audit_world, exceeds_threshold, observe_world  # noqa: E402


def _player_snap(game: Game) -> Optional[dict]:
    p = game.store.get_player(game.world_id) if game.world_id else None
    if not p:
        return None
    keys = ("name", "x", "y", "hp", "hp_max", "atk", "def", "level", "gold")
    return {k: p.get(k) for k in keys}


def _build_game(args, need_world: bool = True) -> Game:
    overrides: Dict[str, Any] = {"game": {"db_path": args.db}}
    if getattr(args, "allow_mixed", False):
        overrides["game"]["allow_mixed_backend"] = True
    llm_ov: Dict[str, Any] = {}
    if getattr(args, "mock", False):
        llm_ov["mock"] = True
    if getattr(args, "cache", None):
        llm_ov["cache_path"] = args.cache
    if llm_ov:
        overrides["llm"] = llm_ov
    cfg = load_config(args.config, overrides)
    game = Game(cfg, verbose=getattr(args, "verbose", False))
    if need_world:
        game.load_world(getattr(args, "world_id", None))
    return game


def _emit(obj: Any, stream: TextIO = sys.stdout) -> None:
    stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
    stream.flush()


# ----------------------------------------------------------------- commands

def cmd_new(args) -> int:
    game = _build_game(args, need_world=False)
    try:
        if args.no_story:
            game.auto_story = False
        seed = args.seed if args.seed is not None else None
        hint = args.hint or ""
        world = game.new_world(seed=seed, hint=hint, genre=getattr(args, "genre", None))
        row = game.store.get_world(game.world_id) or world
        res = {
            "ok": True,
            "world_id": game.world_id,
            "name": row.get("name", ""),
            "era": row.get("era", ""),
            "seed": row.get("seed"),
            "summary": row.get("summary", ""),
            "premise": prompts.world_field(row, "premise", ""),
            "magic": prompts.world_field(row, "magic_system", ""),
            "tech": prompts.world_field(row, "tech_baseline", ""),
            "genre": prompts.world_field(row, "genre", ""),
            "backend": game.llm.backend_name,
            "tick": game.tick(),
            "player": _player_snap(game),
            "llm": {"backend": game.llm.backend_name,
                    "stats": dict(game.llm.stats)},
            "db": args.db,
        }
        _emit(res)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must answer in JSON
        if getattr(args, "verbose", False):
            traceback.print_exc()
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        game.close()


class _Session:
    def __init__(self, game: Game):
        self.game = game
        self.llm_ms = 0.0
        self._real_stdout = sys.stdout
        orig_chat = game.llm.chat

        def timed_chat(*a, **kw):
            t0 = time.perf_counter()
            try:
                return orig_chat(*a, **kw)
            finally:
                self.llm_ms += (time.perf_counter() - t0) * 1000.0

        game.llm.chat = timed_chat  # instance attribute shadows method
        if hasattr(game.llm, "chat_tools"):
            orig_chat_tools = game.llm.chat_tools

            def timed_chat_tools(*a, **kw):
                t0 = time.perf_counter()
                try:
                    return orig_chat_tools(*a, **kw)
                finally:
                    self.llm_ms += (time.perf_counter() - t0) * 1000.0

            game.llm.chat_tools = timed_chat_tools

    def run_lines(self, lines: List[str]) -> int:
        game = self.game
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            before_calls = int(game.llm.stats.get("calls", 0))
            before_ms = self.llm_ms
            buf = io.StringIO()
            ok = True
            errors: List[str] = []
            keep_going = True
            try:
                with contextlib.redirect_stdout(buf):
                    keep_going = bool(game.execute(line))
            except Exception as exc:  # noqa: BLE001 - report, don't crash session
                ok = False
                errors.append(f"{type(exc).__name__}: {exc}")
                if getattr(game, "_harness_verbose", False):
                    errors.append(traceback.format_exc())
            after_calls = int(game.llm.stats.get("calls", 0))
            rec = {
                "ok": ok,
                "cmd": line,
                "out": buf.getvalue(),
                "llm_calls": after_calls - before_calls,
                "llm_ms": round(self.llm_ms - before_ms, 1),
                "tick": game.tick(),
                "player": _player_snap(game),
                "errors": errors,
            }
            self._real_stdout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._real_stdout.flush()
            if not keep_going:
                break
        return 0


def _read_script(path: Optional[str]) -> List[str]:
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.readlines()
    return sys.stdin.readlines()


def cmd_repl(args, script_path: Optional[str] = None) -> int:
    if script_path is None:
        script_path = getattr(args, "script_path", None) or getattr(args, "script", None)
    game = _build_game(args, need_world=True)
    game._harness_verbose = bool(getattr(args, "verbose", False))
    try:
        game.check_backend_matches()
        sess = _Session(game)
        return sess.run_lines(_read_script(script_path))
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "cmd": "", "out": "", "llm_calls": 0, "llm_ms": 0.0,
               "tick": game.tick() if game.world_id else 0,
               "player": _player_snap(game) if game.world_id else None,
               "errors": [f"{type(exc).__name__}: {exc}"]})
        return 1
    finally:
        game.close()


def cmd_script(args) -> int:
    return cmd_repl(args, script_path=args.file)


def cmd_observe(args) -> int:
    game = _build_game(args, need_world=True)
    try:
        snap = observe_world(game, radius=max(1, int(args.radius)))
        print(json.dumps(snap, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001
        if getattr(args, "verbose", False):
            traceback.print_exc()
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        game.close()


def _audit_report_md(result: dict) -> str:
    lines = [
        f"# 世界一致性审计：{result.get('world', '')}",
        "",
        f"- 世界 id：{result.get('world_id')}",
        f"- tick：{result.get('tick')}",
        f"- 后端：{result.get('backend')}",
        f"- 计数：{result.get('counts')}",
    ]
    if result.get("llm", {}).get("ran"):
        lines += [f"- LLM 审计评价：{result['llm'].get('verdict', '')}", ""]
    lines += ["", "## 矛盾列表", ""]
    if not result.get("contradictions"):
        lines.append("- 未发现矛盾")
    for c in result.get("contradictions", []):
        lines.append(
            f"- [{c.get('severity')}/{c.get('category')}] `{c.get('check')}` "
            f"{c.get('where')}：{c.get('issue')}  依据：{c.get('evidence')}"
        )
    return "\n".join(lines) + "\n"


def cmd_audit(args) -> int:
    game = _build_game(args, need_world=True)
    try:
        if args.use_llm and not args.mock and not game.llm.ping():
            _emit({"ok": False, "error": "无法连接本地大模型，审计未执行"})
            return 2
        result = audit_world(game, use_llm=bool(args.use_llm), seed=int(args.seed))
        if args.report:
            os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
            if args.report.endswith(".json"):
                with open(args.report, "w", encoding="utf-8") as fh:
                    json.dump(result, fh, ensure_ascii=False, indent=2)
            else:
                with open(args.report, "w", encoding="utf-8") as fh:
                    fh.write(_audit_report_md(result))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if exceeds_threshold(result["counts"], args.fail_on) else 0
    except Exception as exc:  # noqa: BLE001
        if getattr(args, "verbose", False):
            traceback.print_exc()
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        game.close()


# ------------------------------------------------------------------- cli

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="配置文件路径（如 configs/local9931.json）")
    common.add_argument("--db", default="data/harness.db", help="SQLite 存档路径")
    common.add_argument("--cache", default=None, help="LLM 缓存数据库路径（覆盖配置）")
    common.add_argument("--mock", action="store_true", help="强制使用确定性 Mock 后端")
    common.add_argument("--world-id", type=int, default=None, help="指定世界 id（默认最新）")
    common.add_argument("--allow-mixed", action="store_true",
                        help="允许用不同后端读写同一存档")
    common.add_argument("-v", "--verbose", action="store_true")

    p = argparse.ArgumentParser(description="LLM-PCG 无头 JSON 测试/代理接口")
    sub = p.add_subparsers(dest="sub", required=True)

    p_new = sub.add_parser("new", parents=[common], help="新建世界并输出 JSON 概要")
    p_new.add_argument("--seed", type=int, default=None)
    p_new.add_argument("--hint", default="", help="世界生成提示")
    p_new.add_argument("--genre", default=None,
                       help="世界题材：frontier/folklore/age_of_sail/industrial/eastern/post_ruin/auto")
    p_new.add_argument("--no-story", action="store_true", help="新世界后不立刻生成任务线")
    p_new.set_defaults(func=cmd_new)

    p_repl = sub.add_parser("repl", parents=[common],
                            help="逐行执行指令，每条输出一行 JSON（stdin 或 --script）")
    p_repl.add_argument("--script", default=None, help="指令文件；缺省从 stdin 读取")
    p_repl.set_defaults(func=cmd_repl, script_path=None)

    p_script = sub.add_parser("script", parents=[common], help="批量执行指令文件（JSONL 输出）")
    p_script.add_argument("file", help="指令文件，每行一条指令，# 开头为注释")
    p_script.set_defaults(func=cmd_script)

    p_obs = sub.add_parser("observe", parents=[common], help="输出世界/玩家/周围NPC/事件的结构化快照")
    p_obs.add_argument("--radius", type=int, default=8)
    p_obs.set_defaults(func=cmd_observe)

    p_audit = sub.add_parser("audit", parents=[common], help="结构化一致性审计（确定性 + 可选 LLM）")
    p_audit.add_argument("--llm", dest="use_llm", action="store_true", help="同时做 LLM 语义审计")
    p_audit.add_argument("--fail-on", choices=("low", "medium", "high"), default="medium",
                         help="达到该严重度即返回非零退出码（默认 medium）")
    p_audit.add_argument("--seed", type=int, default=1234)
    p_audit.add_argument("--report", default=None, help="写入报告文件（.json 或 .md）")
    p_audit.set_defaults(func=cmd_audit)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sub == "repl":
        args.script_path = args.script
    try:
        try:
            return int(args.func(args))
        except BrokenPipeError:
            return 0
    except BrokenPipeError:
        return 0
    except Exception as exc:  # noqa: BLE001 - e.g. missing world / bad --db
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
