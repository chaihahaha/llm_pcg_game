"""Acceptance tests for the P2 harness/audit batch (F-25, F-30 .. F-32)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pcg.config import load_config  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.observe import audit_world, build_archive_material, exceeds_threshold  # noqa: E402

HARNESS = os.path.join(ROOT, "scripts", "harness.py")


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


def cleanup(*paths: str) -> None:
    for p in paths:
        if not p:
            continue
        for suf in ("", "-wal", "-shm"):
            if os.path.exists(p + suf):
                os.remove(p + suf)


class TestHarnessCLI(unittest.TestCase):
    def setUp(self):
        self.db = fresh("test_harness_cli.db")

    def tearDown(self):
        cleanup(self.db)

    def _run(self, args, stdin_text=None):
        return subprocess.run(
            [sys.executable, HARNESS] + args, input=stdin_text, capture_output=True,
            text=True, cwd=ROOT, timeout=120,
        )

    def test_f30_new_repl_observe_audit_cli(self):
        p = self._run(["new", "--db", self.db, "--seed", "5", "--mock", "--no-story"])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        new = json.loads(p.stdout)
        for key in ("ok", "world_id", "name", "era", "summary", "premise",
                    "magic", "tech", "genre", "backend", "tick", "player", "llm"):
            self.assertIn(key, new)
        self.assertTrue(new["ok"])
        self.assertEqual(new["backend"], "mock")
        self.assertTrue(new["magic"])
        self.assertTrue(new["tech"])

        # JSON Lines REPL protocol
        p = self._run(["repl", "--db", self.db, "--mock"],
                      stdin_text="look\n完全不认识的指令\nquit\n")
        self.assertEqual(p.returncode, 0, p.stderr)
        recs = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
        self.assertEqual(len(recs), 3)
        for rec in recs:
            for key in ("ok", "cmd", "out", "llm_calls", "llm_ms", "tick", "player", "errors"):
                self.assertIn(key, rec)
            self.assertTrue(rec["ok"], rec)
            self.assertEqual(rec["errors"], [])
        self.assertIn("位置", recs[0]["out"])
        self.assertEqual(recs[0]["llm_calls"], 0)
        self.assertEqual(recs[2]["cmd"], "quit")

        # observe snapshot
        p = self._run(["observe", "--db", self.db, "--mock", "--radius", "2"])
        self.assertEqual(p.returncode, 0, p.stderr)
        snap = json.loads(p.stdout)
        self.assertEqual(snap["backend"], "mock")
        self.assertIn("world", snap)
        self.assertIn("player", snap)
        self.assertIn("nearby", snap)
        self.assertIn("events", snap)
        self.assertIn("rules", snap)
        self.assertIn("patches", snap)
        self.assertIn("actions", snap)
        self.assertIn("llm", snap)
        for n in snap["nearby"]["npcs"]:
            self.assertIn("mood", n)
            self.assertIn("mood_label", n)
            for k in ("hunger", "fatigue", "anger", "morale", "condition", "derived_mood"):
                self.assertIn(k, n["sim"])
        self.assertTrue(snap["nearby"]["tiles"])

        # audit clean on fresh mock world
        p = self._run(["audit", "--db", self.db, "--mock", "--fail-on", "medium"])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        res = json.loads(p.stdout)
        self.assertEqual(res["counts"]["high"], 0)
        self.assertEqual(res["counts"]["medium"], 0)
        self.assertFalse(res["llm"]["ran"])

    def test_f30_script_subcommand_and_bad_db_json(self):
        p = self._run(["new", "--db", self.db, "--seed", "5", "--mock", "--no-story"])
        self.assertEqual(p.returncode, 0)
        cmd_file = os.path.join(ROOT, "data", "test_harness_cmds.txt")
        with open(cmd_file, "w", encoding="utf-8") as fh:
            fh.write("# comment\n\nlook\nstats\n")
        try:
            p = self._run(["script", cmd_file, "--db", self.db, "--mock"])
            self.assertEqual(p.returncode, 0, p.stderr)
            recs = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
            self.assertEqual([r["cmd"] for r in recs], ["look", "stats"])
            self.assertTrue(all(r["ok"] for r in recs))
        finally:
            os.remove(cmd_file)
        missing = fresh("test_harness_missing.db")
        try:
            p = self._run(["observe", "--db", missing, "--mock"])
            self.assertEqual(p.returncode, 1)
            data = json.loads(p.stdout)
            self.assertFalse(data["ok"])
            self.assertIn("error", data)
        finally:
            cleanup(missing)


class TestAuditChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None, {
            "llm": {"mock": True, "cache": False,
                    "cache_path": fresh("test_harness_cache.db")},
            "game": {"db_path": fresh("test_harness_audit.db")},
            "evolution": {"enabled": False},
        })
        self.game = Game(self.cfg)
        self.game.auto_story = False
        self.game.new_world(seed=11)
        self.store = self.game.store
        self.wid = self.game.world_id
        self.px, self.py = self.game.player.x, self.game.player.y
        chunk = self.store.get_node(self.wid, 3, (self.px // 16) * 16,
                                    (self.py // 16) * 16)
        self.chunk_id = chunk["id"] if chunk else None

    def tearDown(self):
        self.game.close()
        cleanup(os.path.join(ROOT, "data", "test_harness_audit.db"),
                os.path.join(ROOT, "data", "test_harness_cache.db"))

    def _free_tile(self, dx, dy):
        x, y = self.px + dx, self.py + dy
        t = self.store.get_tile(self.wid, x, y)
        self.assertIsNotNone(t, f"tile ({x},{y}) not materialized")
        self.assertFalse(self.store.objects_at(self.wid, x, y))
        self.assertFalse(self.store.npcs_at(self.wid, x, y))
        return x, y

    def test_f25_deterministic_audit_catches_injected_contradictions(self):
        store, wid = self.store, self.wid
        # event / time anomalies
        store.add_event(wid, 1, 3, self.chunk_id, self.px, self.py, "sim", "",
                        {"action": "collapsed", "actor": "测试员"}, source="engine")
        store.add_event(wid, 2, 3, self.chunk_id, self.px, self.py, "sim", "",
                        {"action": "collapsed", "actor": "测试员"}, source="engine")
        store.add_event(wid, 5, 3, self.chunk_id, self.px, self.py, "sim", "",
                        {"action": "died", "actor": "亡者甲"}, source="engine")
        store.add_event(wid, 6, 3, self.chunk_id, self.px, self.py, "sim", "",
                        {"action": "ate", "actor": "亡者甲"}, source="engine")
        store.add_event(wid, 7, 3, self.chunk_id, self.px, self.py, "sim", "",
                        {"action": "died", "actor": "亡者甲"}, source="engine")
        store.add_event(wid, 2, 3, self.chunk_id, self.px, self.py, "sim",
                        "第99天发生了怪事", {"action": "note"}, source="engine")
        # NPC anomalies
        x, y = self._free_tile(3, 3)
        store.update_tile_fields(wid, x, y, terrain="mountain")
        store.add_npc(wid, x, y, "山中人", "人类", "测试")
        x2, y2 = self._free_tile(4, 4)
        store.add_object(wid, x2, y2, "rock", "大石", "实心", solid=1)
        store.add_npc(wid, x2, y2, "石中人", "人类", "测试")
        bad = store.add_npc(wid, *self._free_tile(5, 5), "乱绪者", "人类", "测试")
        store.update_npc(bad, mood="wary_exhausted")
        dup = store.add_npc(wid, *self._free_tile(6, 6), "同名者", "人类", "测试")
        store.add_npc(wid, *self._free_tile(7, 7), "同名者", "人类", "测试")
        # object anomalies
        x3, y3 = self._free_tile(5, 6)
        store.add_object(wid, x3, y3, "rock", "空心石", "测试", solid=0)
        store.add_object(wid, self.px + 200, self.py + 200, "rock", "虚空石", "测试", solid=1)
        x4, y4 = self._free_tile(6, 7)
        store.add_object(wid, x4, y4, "object", "怪石", "表面 bubbled 冒泡", solid=0)
        store.update_object(store.objects_at(wid, x4, y4)[0]["id"], desc="表面 bubbled 冒泡")
        x5, y5 = self._free_tile(7, 6)
        oid = store.add_object(wid, x5, y5, "object", "旧墙", "这里再次出现裂痕", solid=0)
        store.update_object(oid, desc="这里再次出现裂痕")
        store.add_event(wid, 3, 3, self.chunk_id, self.px, self.py, "llm",
                        "The hero rested here")
        # ghost references
        store.upsert_relation(wid, "npc", "幽灵甲", "player", "旅人",
                              kind="仇敌", value=-4)
        store.add_memory(wid, 999999, 4, "fact", "不存在的人的记忆")
        store.add_memory(wid, dup, 4, "fact", "他记得一位不存在的老友", about="不存在的老友")
        store.set_story(wid, 4, "寻人", "寻找不存在的人",
                        data={"refs": [{"kind": "npc", "name": "不存在的人"}]})
        # future event
        store.add_event(wid, 500, 3, self.chunk_id, self.px, self.py, "llm", "来自未来")
        store.commit()

        res = audit_world(self.game)
        checks = {c["check"] for c in res["contradictions"]}
        for expected in (
            "duplicate_collapse", "activity_after_death", "duplicate_died",
            "event_time_out_of_range", "time_wording_out_of_range",
            "npc_on_solid_terrain", "npc_on_solid_object", "invalid_mood",
            "duplicate_npc_name", "object_solid_mismatch", "object_without_tile",
            "english_leak", "unsupported_rewrite", "ghost_relation",
            "ghost_memory", "ghost_memory_about", "ghost_story_ref",
        ):
            self.assertIn(expected, checks, f"missing audit check {expected}")
        by_check = {}
        for c in res["contradictions"]:
            by_check.setdefault(c["check"], []).append(c)
        self.assertEqual(by_check["duplicate_collapse"][0]["severity"], "high")
        self.assertEqual(by_check["activity_after_death"][0]["severity"], "high")
        self.assertEqual(by_check["ghost_relation"][0]["severity"], "high")
        self.assertGreaterEqual(res["counts"]["high"], 4)
        self.assertTrue(exceeds_threshold(res["counts"], "medium"))
        self.assertTrue(exceeds_threshold(res["counts"], "high"))
        self.assertGreaterEqual(res["counts"]["total"],
                                res["counts"]["high"] + res["counts"]["medium"])

        # markdown report helper via CLI is covered in CLI test; check material builder
        material = build_archive_material(self.game)
        self.assertIn("事件流水", material)
        self.assertIn("测试员", material)

    def test_f25_threshold_semantics(self):
        self.assertFalse(exceeds_threshold({"high": 0, "medium": 0, "low": 2}, "medium"))
        self.assertTrue(exceeds_threshold({"high": 0, "medium": 0, "low": 2}, "low"))
        self.assertFalse(exceeds_threshold({"high": 0, "medium": 1, "low": 0}, "high"))
        self.assertTrue(exceeds_threshold({"high": 1, "medium": 0, "low": 0}, "medium"))


class TestRegressEval(unittest.TestCase):
    def test_f31_regress_mock_full_loop(self):
        db = fresh("test_regress_mock.db")
        cache = fresh("test_regress_cache.db")
        report = os.path.join(ROOT, "outputs", "test_regress_report.json")
        try:
            p = subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "regress_eval.py"),
                 "--db", db, "--cache", cache, "--report", report, "--seed", "7"],
                capture_output=True, text=True, cwd=ROOT, timeout=180,
            )
            self.assertEqual(p.returncode, 0, p.stdout + "\n" + p.stderr)
            with open(report, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertTrue(data["ok"])
            names = [s["step"] for s in data["steps"]]
            for required in ("new", "look", "inspect", "talk", "attack",
                             "free_action", "wait", "reload", "audit"):
                self.assertIn(required, names)
            self.assertTrue(all(s["ok"] for s in data["steps"]), data["steps"])
            self.assertEqual(data["counts"].get("high", 0), 0)
            self.assertEqual(data["counts"].get("medium", 0), 0)
        finally:
            cleanup(db, cache)
            if os.path.exists(report):
                os.remove(report)


if __name__ == "__main__":
    unittest.main()
