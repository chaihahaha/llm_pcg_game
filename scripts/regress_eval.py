#!/usr/bin/env python3
"""Fixed-end-to-end regression for the LLM-PCG game through the JSON harness.

Runs the full play loop in an isolated save:

    new world -> look -> inspect -> talk -> attack -> free action -> wait
    -> observe -> reload (fresh process) -> audit

Two modes:

    python3 scripts/regress_eval.py              # deterministic mock, seconds
    python3 scripts/regress_eval.py --real       # local 9931 real model
    python3 scripts/regress_eval.py --real --llm-audit --seed 42

Every step is executed through ``scripts/harness.py`` so this also tests that
the agent-facing JSON protocol stays usable.  Artifacts go into ``data/`` and
``outputs/`` (never ``/tmp``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pcg.terrain import is_solid  # noqa: E402

HARNESS = os.path.join(ROOT, "scripts", "harness.py")
DIRS = [("n", (0, -1)), ("s", (0, 1)), ("a", (-1, 0)), ("d", (1, 0)),
        ("ne", (1, -1)), ("nw", (-1, -1)), ("se", (1, 1)), ("sw", (-1, 1))]


def _remove_db(path: str) -> None:
    for suf in ("", "-wal", "-shm"):
        p = path + suf
        if os.path.exists(p):
            os.remove(p)


class Regress:
    def __init__(self, args):
        self.args = args
        self.real = bool(args.real)
        self.mode = "real" if self.real else "mock"
        self.seed = int(args.seed)
        self.steps: List[dict] = []
        self.records: List[dict] = []
        self.db = args.db or os.path.join(
            "data", "regress_eval_9931.db" if self.real else "regress_eval_mock.db")
        if not os.path.isabs(self.db):
            self.db = os.path.join(ROOT, self.db)
        self.cache = args.cache
        if self.cache is None and not self.real:
            self.cache = os.path.join(ROOT, "data", "regress_eval_mock_cache.db")
        if self.args.fresh:
            _remove_db(self.db)
            if not self.real and self.cache:
                _remove_db(self.cache)
        self.config = args.config
        if self.real and not self.config:
            self.config = os.path.join(ROOT, "configs", "local9931.json")
        self.report_path = args.report or os.path.join(
            "outputs", f"regress_eval_{self.mode}.json")
        if not os.path.isabs(self.report_path):
            self.report_path = os.path.join(ROOT, self.report_path)
        self.base: List[str] = ["--db", self.db]
        if self.config:
            self.base += ["--config", self.config]
        if self.cache:
            self.base += ["--cache", self.cache]
        if not self.real:
            self.base.append("--mock")

    # -------------------------------------------------------------- helpers
    def _cmd(self, sub: str, extra: List[str]) -> List[str]:
        return [sys.executable, HARNESS, sub] + self.base + extra

    def _run_proc(self, sub: str, extra: List[str], stdin_text: Optional[str] = None,
                  timeout: int = 900) -> Tuple[int, str, str]:
        cmd = self._cmd(sub, extra)
        try:
            proc = subprocess.run(cmd, input=stdin_text, capture_output=True,
                                  text=True, timeout=timeout, cwd=ROOT)
            return proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired:
            return 124, "", f"timeout after {timeout}s"

    def _json(self, sub: str, extra: List[str], timeout: int = 900) -> dict:
        rc, out, err = self._run_proc(sub, extra, timeout=timeout)
        try:
            data = json.loads(out)
        except ValueError:
            data = {"ok": False, "error": f"non-json output (rc={rc}): {out[:300]} {err[:300]}"}
        data["_rc"] = rc
        return data

    def _commands(self, commands: List[str], timeout: int = 900) -> List[dict]:
        rc, out, err = self._run_proc("repl", [], stdin_text="\n".join(commands) + "\n",
                                      timeout=timeout)
        recs: List[dict] = []
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                rec = {"ok": False, "cmd": "?", "out": line, "errors": ["non-json line"]}
            recs.append(rec)
        if rc != 0 and not recs:
            recs.append({"ok": False, "cmd": "?", "out": "", "errors": [f"rc={rc} {err[:300]}"]})
        if rc != 0 and recs and not recs[-1].get("ok", True):
            recs[-1].setdefault("errors", []).append(f"harness rc={rc}: {err[:200]}")
        self.records.extend(recs)
        return recs

    def _step(self, name: str, ok: bool, detail: str = "") -> bool:
        self.steps.append({"step": name, "ok": bool(ok), "detail": detail})
        mark = "ok " if ok else "FAIL"
        print(f"[{mark}] {name}: {detail}", flush=True)
        return bool(ok)

    # -------------------------------------------------------------- scenario
    def plan_path(self, snap: dict, npc: dict) -> Optional[List[str]]:
        px, py = int(snap["player"]["x"]), int(snap["player"]["y"])
        tx, ty = int(npc["x"]), int(npc["y"])
        if max(abs(px - tx), abs(py - ty)) <= 1:
            return []
        tiles = {(int(t["x"]), int(t["y"])): t for t in snap["nearby"]["tiles"]}
        blocked = set()
        for pos, t in tiles.items():
            if is_solid(t.get("terrain", "")):
                blocked.add(pos)
        for o in snap["nearby"]["objects"]:
            if o.get("alive", 1) and int(o.get("solid") or 0):
                blocked.add((int(o["x"]), int(o["y"])))
        for n in snap["nearby"]["npcs"]:
            if n.get("alive", 1):
                blocked.add((int(n["x"]), int(n["y"])))
        blocked.add((tx, ty))

        def is_goal(pos):
            x, y = pos
            return max(abs(x - tx), abs(y - ty)) == 1 and pos not in blocked

        if (px, py) not in tiles:
            return None
        q = deque([(px, py)])
        prev: Dict[Tuple[int, int], Tuple[Optional[Tuple[int, int]], str]] = {
            (px, py): (None, "")}
        goal = None
        while q:
            cur = q.popleft()
            if cur != (px, py) and is_goal(cur):
                goal = cur
                break
            cx, cy = cur
            for dname, (dx, dy) in DIRS:
                nxt = (cx + dx, cy + dy)
                if nxt in prev or nxt not in tiles or nxt in blocked:
                    continue
                prev[nxt] = (cur, dname)
                q.append(nxt)
        if goal is None:
            return None
        path: List[str] = []
        cur = goal
        while prev[cur][0] is not None:
            parent, dname = prev[cur]
            path.append(dname)
            cur = parent
        path.reverse()
        return path

    def run(self) -> int:
        t0 = time.time()
        print(f"=== regress_eval ({self.mode}, seed={self.seed}, db={self.db}) ===", flush=True)

        # 1. new world
        new_extra = ["--seed", str(self.seed)]
        if self.args.hint:
            new_extra += ["--hint", self.args.hint]
        new = self._json("new", new_extra, timeout=1800 if self.real else 300)
        ok_new = bool(new.get("ok")) and bool(new.get("name")) and bool(new.get("summary"))
        self._step("new", ok_new,
                   f"world={new.get('name')} id={new.get('world_id')} "
                   f"backend={new.get('backend')} tick={new.get('tick')} "
                   f"magic={'yes' if new.get('magic') else 'EMPTY'} "
                   f"tech={'yes' if new.get('tech') else 'EMPTY'}")
        if not ok_new:
            return self.finish(t0, False, {"new": new})
        if self.real and new.get("backend") != "http":
            self._step("real_backend", False,
                       f"期望 http 后端，实际 {new.get('backend')}（模型可能不可达并回退 mock）")
            return self.finish(t0, False, {"new": new})
        world_id = new["world_id"]

        # 2. observe initial snapshot
        snap0 = self._json("observe", ["--radius", "14", "--world-id", str(world_id)])
        if snap0.get("ok") is False:
            self._step("observe_initial", False, str(snap0.get("error", "")))
        alive_npcs = [n for n in (snap0.get("nearby") or {}).get("npcs", [])
                      if n.get("alive", 1)]
        px, py = int(snap0["player"]["x"]), int(snap0["player"]["y"])
        nearest = min(alive_npcs, key=lambda n: max(abs(n["x"] - px), abs(n["y"] - py))) \
            if alive_npcs else None

        # 3. look
        recs = self._commands(["look"])
        ok_look = bool(recs) and recs[0].get("ok") and "位置" in recs[0].get("out", "")
        self._step("look", ok_look, f"chars={len(recs[0].get('out', ''))}" if recs else "no output")
        if recs:
            px, py = int(recs[0]["player"]["x"]), int(recs[0]["player"]["y"])

        # 4. inspect current tile
        recs = self._commands([f"inspect {px} {py}"])
        ok_insp = bool(recs) and recs[0].get("ok") and "地形：" in recs[0].get("out", "")
        self._step("inspect", ok_insp,
                   recs[0].get("out", "").splitlines()[1] if ok_insp else str(recs[:1]))

        # 5. approach + talk
        talk_ok = False
        if nearest is None:
            self._step("talk", False, "observe 半径 14 内没有存活 NPC")
        else:
            path = self.plan_path(snap0, nearest)
            if path is None:
                self._step("talk", False, f"无法找到通往 {nearest['name']} 相邻格的路径")
            else:
                cmds = [f"move {d}" for d in path] + [f"talk {nearest['name']} 你好"]
                recs = self._commands(cmds, timeout=900)
                last = recs[-1] if recs else {}
                talk_ok = bool(last.get("ok")) and bool(str(last.get("out", "")).strip())
                self._step("talk", talk_ok,
                           f"{nearest['name']} path={len(path)} "
                           f"out={str(last.get('out', ''))[:80]!r}")

                # 6. attack the same NPC
                recs2 = self._commands([f"attack {nearest['name']}"])
                last2 = recs2[-1] if recs2 else {}
                atk_ok = bool(last2.get("ok")) and bool(str(last2.get("out", "")).strip())
                self._step("attack", atk_ok, str(last2.get("out", ""))[:90])

        # 7. free-form action
        recs3 = self._commands(["do 仔细查看脚下的地面"])
        last3 = recs3[-1] if recs3 else {}
        free_ok = bool(last3.get("ok")) and bool(str(last3.get("out", "")).strip())
        self._step("free_action", free_ok,
                   f"llm_calls={last3.get('llm_calls')} out={str(last3.get('out', ''))[:80]!r}")

        # 8. wait for evolution
        before_tick = int(last3.get("tick") or 0)
        recs4 = self._commands([f"wait {self.args.wait_hours}"])
        last4 = recs4[-1] if recs4 else {}
        wait_ok = bool(last4.get("ok")) and int(last4.get("tick") or 0) > before_tick
        self._step("wait", wait_ok,
                   f"tick {before_tick}->{last4.get('tick')} "
                   f"llm_calls={last4.get('llm_calls')}")

        # 9. observe after play
        snap1 = self._json("observe", ["--radius", "10", "--world-id", str(world_id)])
        self._step("observe_after", snap1.get("ok") is not False,
                   f"tick={snap1.get('tick')} npcs={len((snap1.get('nearby') or {}).get('npcs', []))} "
                   f"events={len(snap1.get('events') or [])} pending={snap1.get('pending_events')}")

        # 10. reload in a fresh process and check persistence
        reload_cmds = ["look", "journal 5", "stats", "world", "rules"]
        recs5 = self._commands(reload_cmds)
        ok_reload = len(recs5) == len(reload_cmds) and all(r.get("ok") for r in recs5)
        persist_ok = False
        if ok_reload and snap1.get("player") and recs5:
            a, b = snap1["player"], recs5[0].get("player") or {}
            persist_ok = all(a.get(k) == b.get(k) for k in
                             ("x", "y", "hp", "hp_max", "level", "gold"))
            persist_ok = persist_ok and int(recs5[0].get("tick", -1)) == int(snap1.get("tick", -2))
        self._step("reload", ok_reload and persist_ok,
                   f"persist={persist_ok} cmds_ok={ok_reload}")

        # 11. structured audit
        audit_extra = ["--world-id", str(world_id), "--fail-on", "medium"]
        if self.args.llm_audit:
            audit_extra.append("--llm")
        audit = self._json("audit", audit_extra, timeout=1800 if self.real else 300)
        counts = audit.get("counts") or {}
        audit_ok = int(audit.get("_rc", 1)) == 0
        self._step("audit", audit_ok,
                   f"counts={counts} llm_ran={bool((audit.get('llm') or {}).get('ran'))}")
        if not audit_ok:
            for c in (audit.get("contradictions") or [])[:10]:
                print(f"    [{c.get('severity')}/{c.get('check')}] {c.get('where')}: "
                      f"{c.get('issue')} ({c.get('evidence')})", flush=True)

        all_ok = all(s["ok"] for s in self.steps)
        return self.finish(t0, all_ok, {
            "new": new, "observe_before": snap0, "observe_after": snap1,
            "audit": audit, "reload": recs5,
        })

    def finish(self, t0: float, ok: bool, extras: Dict[str, Any]) -> int:
        elapsed = round(time.time() - t0, 2)
        report = {
            "ok": bool(ok),
            "mode": self.mode,
            "seed": self.seed,
            "db": self.db,
            "elapsed_s": elapsed,
            "steps": self.steps,
            "counts": (extras.get("audit") or {}).get("counts", {}),
            "contradictions": (extras.get("audit") or {}).get("contradictions", []),
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.report_path)) or ".", exist_ok=True)
        with open(self.report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        log_path = os.path.join(ROOT, "outputs", f"regress_eval_{self.mode}.jsonl")
        with open(log_path, "w", encoding="utf-8") as fh:
            for r in self.records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"=== {'PASS' if ok else 'FAIL'} ({elapsed}s) report={self.report_path} ===",
              flush=True)
        return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description="LLM-PCG 固定端到端回归（经由 harness JSON 接口）")
    p.add_argument("--real", action="store_true", help="使用真实模型（默认 configs/local9931.json）")
    p.add_argument("--config", default=None, help="配置文件（--real 时默认 configs/local9931.json）")
    p.add_argument("--db", default=None, help="存档路径（默认 data/regress_eval_{mode}.db）")
    p.add_argument("--cache", default=None, help="LLM 缓存路径（mock 默认独立缓存文件）")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hint", default="")
    p.add_argument("--wait-hours", type=int, default=8)
    p.add_argument("--llm-audit", action="store_true", help="审计步骤同时调用 LLM 语义审计")
    p.add_argument("--report", default=None)
    p.add_argument("--fresh", action="store_true", default=True,
                   help="每次运行使用干净的存档（默认开启）")
    p.add_argument("--keep-db", dest="fresh", action="store_false",
                   help="保留已有存档（在最新世界上继续跑）")
    args = p.parse_args()
    return Regress(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
