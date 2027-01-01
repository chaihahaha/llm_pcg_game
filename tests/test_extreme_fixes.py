"""Regression tests for the adversarial/long-horizon probe findings.

Every test creates its own save under data/ and uses the mock backend.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pcg import entities, sandbox  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.db import Store  # noqa: E402
from pcg.game import Game, MAX_COMMAND_CHARS  # noqa: E402
from pcg.rules import RuntimeRules  # noqa: E402
from pcg.terrain import is_solid  # noqa: E402
from pcg.world import LOD_CHUNK  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


def make_game(name: str, seed: int = 31) -> Game:
    cfg = load_config(None, {
        "llm": {"mock": True, "cache": False, "cache_path": fresh(f"test_xf_{name}_cache.db")},
        "game": {"db_path": fresh(f"test_xf_{name}.db")},
        "world": {"seed": seed, "genre": "frontier", "start_x": 72, "start_y": 72},
        "evolution": {"enabled": False},
        "narration": {"enabled": False},
    })
    g = Game(cfg)
    g.auto_story = False
    g.new_world(seed=seed, genre="frontier")
    return g


def pick_tile(g: Game, solid: bool | None = None, free: bool = True, exclude=()):
    """Find a tile in the starting chunk matching solidity/occupancy."""
    for t in g.store.list_tiles(g.world_id, 56, 56, 87, 87):
        x, y = t["x"], t["y"]
        if (x, y) in exclude:
            continue
        if solid is not None and bool(is_solid(t["terrain"])) != solid:
            continue
        if free:
            if (x, y) == (g.player.x, g.player.y):
                continue
            if g.store.objects_at(g.world_id, x, y):
                continue
            if g.store.npcs_at(g.world_id, x, y):
                continue
        return t
    return None


def ensure_tile(g: Game, terrain: str, used=None):
    """Create a clean cell with a specific terrain (empty of objects/NPCs)."""
    used = used if used is not None else set()
    t = pick_tile(g, free=True, exclude=used)
    assert t is not None
    x, y = t["x"], t["y"]
    g.store.upsert_tile(g.world_id, x, y, terrain, biome=terrain)
    g.store.commit()
    used.add((x, y))
    return x, y


def run(g: Game, line: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        g.execute(line)
    return buf.getvalue()


class TestCanEnterSemantics(unittest.TestCase):
    def setUp(self):
        self.game = make_game("can_enter")

    def tearDown(self):
        self.game.close()

    def test_extra_solid_terrain_blocks_and_extra_passable_clears(self):
        g = self.game
        t = pick_tile(g, solid=False)
        x, y, terrain = t["x"], t["y"], t["terrain"]
        g.rules.set_rule("extra_solid_terrain", [terrain], reason="t", tick=1)
        ok, why = entities.can_enter(g.store, g.world_id, x, y, g.rules)
        self.assertFalse(ok, "extra_solid_terrain must actually block")
        self.assertIn("阻止", why)
        # extra_passable overrides the extra_solid law on open ground
        g.rules.set_rule("extra_passable_terrain", [terrain], reason="t", tick=1)
        ok, why = entities.can_enter(g.store, g.world_id, x, y, g.rules)
        self.assertTrue(ok, why)

    def test_extra_passable_does_not_clear_a_solid_object(self):
        g = self.game
        fx, fy = ensure_tile(g, "forest")
        g.rules.set_rule("extra_passable_terrain", ["forest"], reason="t", tick=1)
        ok, why = entities.can_enter(g.store, g.world_id, fx, fy, g.rules)
        self.assertTrue(ok, why)
        g.store.add_object(g.world_id, fx, fy, "rock", "拦路巨石", "solid", solid=1, tick=1)
        ok, why = entities.can_enter(g.store, g.world_id, fx, fy, g.rules)
        self.assertFalse(ok, "a solid object must still block")
        self.assertIn("拦路巨石", why)

    def test_can_enter_hook_true_false_and_none(self):
        g = self.game
        fx, fy = ensure_tile(g, "forest")
        g.store.add_object(g.world_id, fx, fy, "rock", "拦路巨石", "solid", solid=1, tick=1)
        ok, _ = g.rules.add_hook("can_enter", "lambda ctx: True", reason="t", tick=1)
        self.assertTrue(ok)
        ok, why = entities.can_enter(g.store, g.world_id, fx, fy, g.rules)
        self.assertTrue(ok, "hook True should override blocks: " + why)
        ok, _ = g.rules.add_hook("can_enter", "lambda ctx: False", reason="t", tick=1)
        self.assertTrue(ok)
        ok, why = entities.can_enter(g.store, g.world_id, fx, fy, g.rules)
        self.assertFalse(ok)
        self.assertIn("某种力量", why)
        # hook None + extra_passable clears terrain but not the solid object
        g.rules.add_hook("can_enter", "lambda ctx: None", reason="t", tick=1)
        g.rules.set_rule("extra_passable_terrain", ["forest"], reason="t", tick=1)
        ok, why = entities.can_enter(g.store, g.world_id, fx, fy, g.rules)
        self.assertFalse(ok)
        self.assertIn("拦路巨石", why)


class TestEvolutionSafety(unittest.TestCase):
    def setUp(self):
        self.game = make_game("evolution")

    def tearDown(self):
        self.game.close()

    def _node(self):
        return self.game.store.get_node(self.game.world_id, LOD_CHUNK, 64, 64)

    def test_new_npc_rejects_illegal_cells(self):
        g = self.game
        wid = g.world_id
        node = self._node()
        used = set()
        sx, sy = ensure_tile(g, "forest", used)
        ox, oy = ensure_tile(g, "grass", used)
        g.store.add_object(wid, ox, oy, "rock", "占位石", "solid", solid=1, tick=1)
        nx, ny = ensure_tile(g, "grass", used)
        g.store.add_npc(wid, nx, ny, "原住民甲", tick=1)
        g.store.commit()
        cases = {
            "terrain": (sx, sy),
            "player": (g.player.x, g.player.y),
            "object": (ox, oy),
            "npc": (nx, ny),
        }
        for tag, (x, y) in cases.items():
            name = f"非法_{tag}"
            g.evolution._apply_change(3, node, 10, {"type": "new_npc", "x": x, "y": y, "name": name})
            self.assertIsNone(g.store.find_npc_by_name(wid, name), tag)
        # legal free grass cell is accepted
        lx, ly = ensure_tile(g, "grass", used)
        g.evolution._apply_change(3, node, 10, {"type": "new_npc", "x": lx, "y": ly, "name": "合法来客"})
        self.assertIsNotNone(g.store.find_npc_by_name(wid, "合法来客"))

    def test_new_object_collisions_are_rejected(self):
        g = self.game
        wid = g.world_id
        node = self._node()
        # on player
        g.evolution._apply_change(3, node, 10, {
            "type": "new_object", "x": g.player.x, "y": g.player.y,
            "kind": "rock", "name": "天降石", "desc": "x"})
        self.assertEqual(g.store.objects_at(wid, g.player.x, g.player.y), [])
        # on NPC
        nx, ny = ensure_tile(g, "grass")
        g.store.add_npc(wid, nx, ny, "路人", tick=1)
        g.evolution._apply_change(3, node, 10, {
            "type": "new_object", "x": nx, "y": ny,
            "kind": "rock", "name": "压人石", "desc": "x"})
        self.assertEqual(g.store.objects_at(wid, nx, ny), [])
        # solid + solid stacking, non-solid on solid
        tx, ty = ensure_tile(g, "grass")
        g.evolution._apply_change(3, node, 10, {
            "type": "new_object", "x": tx, "y": ty, "kind": "rock", "name": "石甲", "desc": "a"})
        g.evolution._apply_change(3, node, 10, {
            "type": "new_object", "x": tx, "y": ty, "kind": "rock", "name": "石乙", "desc": "b"})
        self.assertEqual(len(g.store.objects_at(wid, tx, ty)), 1)
        g.evolution._apply_change(3, node, 10, {
            "type": "new_object", "x": tx, "y": ty, "kind": "ruin", "name": "草地", "desc": "c"})
        self.assertEqual(len(g.store.objects_at(wid, tx, ty)), 1)
        self.assertEqual(g.store.objects_at(wid, tx, ty)[0]["name"], "石甲")

    def test_object_destroy_rejects_cross_world_and_out_of_scope(self):
        g = self.game
        wid = g.world_id
        node = self._node()
        other = g.store.create_world("别界", 9, "另一纪", "", {"backend": "mock"})
        oid_other = g.store.add_object(other, 5, 5, "tree", "别界的树", "x", solid=1, tick=1)
        g.evolution._apply_change(3, node, 10, {
            "type": "object", "id": oid_other, "destroyed": True, "desc": "越界"})
        self.assertTrue(g.store.get_object(oid_other)["alive"])
        oid_far = g.store.add_object(wid, 9000, 9000, "tree", "远方的树", "x", solid=1, tick=1)
        g.evolution._apply_change(3, node, 10, {
            "type": "object", "id": oid_far, "destroyed": True, "desc": "越距"})
        self.assertTrue(g.store.get_object(oid_far)["alive"])

    def test_npc_movement_obeys_rules_occupancy_and_no_solid_to_solid(self):
        g = self.game
        wid = g.world_id
        a = ensure_tile(g, "forest")
        b = ensure_tile(g, "forest")
        # make them adjacent for solid->solid test
        ax, ay = a
        bx, by = ax + 1, ay
        g.store.upsert_tile(wid, bx, by, "forest", biome="forest")
        nid = g.store.add_npc(wid, ax, ay, "困林人", tick=1)
        g.store.commit()
        npc = g.store.get_npc(nid)
        self.assertFalse(g.evolution._npc_can_enter(npc, bx, by), "solid->solid must be forbidden")
        gx, gy = ensure_tile(g, "grass")
        g.store.add_npc(wid, gx, gy, "占位者", tick=1)
        self.assertFalse(g.evolution._npc_can_enter(npc, gx, gy), "cannot stack on another NPC")
        # extra_solid_terrain applies to NPCs too; find an empty grass cell
        px, py = ensure_tile(g, "grass")
        self.assertTrue(g.evolution._npc_can_enter(npc, px, py))
        g.rules.set_rule("extra_solid_terrain", ["grass"], reason="t", tick=1)
        self.assertFalse(g.evolution._npc_can_enter(npc, px, py))
        # player cell always refused
        self.assertFalse(g.evolution._npc_can_enter(npc, g.player.x, g.player.y))

    def test_malformed_changes_never_crash_or_corrupt(self):
        g = self.game
        node = self._node()
        garbage = [
            {"type": "new_object", "x": "abc", "y": [], "name": {"a": 1}},
            {"type": "new_npc", "x": None, "y": 3, "name": ["x"]},
            {"type": "npc", "name": "no-such", "hp_delta": "bad", "move": ["a", 2]},
            {"type": "object", "id": "not-int", "destroyed": True},
            {"type": "relation", "a_kind": "npc", "a_name": "x", "b_kind": "npc", "b_name": "y",
             "value": "oops"},
            {"type": "tile", "x": 0, "y": 0, "terrain": ["forest"], "desc": None, "detail": None},
            {"type": "memory", "name": ["x"], "text": 123},
            {"type": "patch", "patch_kind": "rule", "key": "hunger_rate", "value": "bad"},
        ]
        for ch in garbage:
            self.assertIsInstance(g.evolution._apply(3, node, 5, {"changes": [ch]}), list)


class TestSimScaleAndClock(unittest.TestCase):
    def setUp(self):
        self.game = make_game("sim")

    def tearDown(self):
        self.game.close()

    def test_objects_and_relations_beyond_old_limits_still_tick(self):
        g = self.game
        wid = g.world_id
        conn = g.store.conn
        conn.executemany(
            "INSERT INTO objects(world_id,x,y,kind,name,desc,solid,hp,hp_max,state_json,"
            "created_tick,updated_tick,alive) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,1)",
            [(wid, 70, 70, "item", f"杂物{i}", "", 0, 0, 0, "{}", 0, 0) for i in range(420)])
        fire_id = g.store.add_object(wid, 71, 70, "fire", "第421堆火", "火", tick=0)
        conn.executemany(
            "INSERT INTO relations(world_id,a_kind,a_name,b_kind,b_name,kind,value,note,updated_tick)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            [(wid, "npc", f"甲{i}", "npc", f"乙{i}", "盟友", 5, "", 0) for i in range(210)])
        g.store.commit()
        g.evolution.sim.step(1000, 6, g.player.x, g.player.y)
        self.assertFalse(g.store.get_object(fire_id)["alive"])
        last = conn.execute("SELECT value FROM relations WHERE world_id=? AND a_name='甲209'",
                            (wid,)).fetchone()
        self.assertEqual(last["value"], 0)

    def test_turned_hostile_sets_grudge_tick(self):
        g = self.game
        wid = g.world_id
        g.rules.set_rule("anger_attack_at", 70.0, reason="t", tick=1)
        g.rules.set_rule("hunger_rate", 0.0, reason="t", tick=1)
        g.rules.set_rule("fatigue_rate", 0.0, reason="t", tick=1)
        nid = g.store.add_npc(wid, g.player.x + 1, g.player.y, "暴怒者", tick=1)
        state = {"sim": {"hunger": 0.0, "fatigue": 0.0, "anger": 95.0, "morale": 50.0}}
        g.store.update_npc(nid, state=state, hostile=0, alive=1)
        g.store.commit()
        g.evolution.sim.step(77, 1, g.player.x, g.player.y)
        after = g.store.get_npc(nid)
        self.assertEqual(after["hostile"], 1)
        self.assertEqual((after["state"].get("sim") or {}).get("grudge_tick"), 77)

    def test_world_ticks_are_isolated_and_legacy_fallback_works(self):
        g = self.game
        wid1 = g.world_id
        g.evolution.advance(10, g.player.x, g.player.y, mode="local")
        self.assertEqual(g.tick(), 10)
        g.new_world(seed=4242, genre="frontier")
        wid2 = g.world_id
        self.assertEqual(g.tick(), 0)
        g.evolution.advance(5, g.player.x, g.player.y, mode="local")
        self.assertEqual(g.tick(), 5)
        g.load_world(wid1)
        self.assertEqual(g.tick(), 10)
        # legacy saves without tick:<id> fall back to the global key once
        g.store.conn.execute("DELETE FROM meta WHERE k=?", (f"tick:{wid1}",))
        g.store.set_meta("tick", 123)
        g.store.commit()
        self.assertEqual(g.store.get_world_tick(wid1), 123)
        g.store.set_world_tick(wid1, 130)
        self.assertEqual(g.store.get_world_tick(wid1), 130)
        self.assertEqual(g.store.get_world_tick(wid2), 5)


class TestSandboxHardening(unittest.TestCase):
    def test_compile_hook_rejects_or_keeps_bounded(self):
        for bad in [
            "lambda ctx: '{0.__class__}'.format(ctx)",
            "lambda ctx: '{0:1000000}'.format('x')",
            "lambda ctx: [x for x in [1] for y in [2]]",
            "lambda ctx: 10 ** 9",
            "lambda ctx: 1 << 100",
            "lambda ctx: f'{1:1000000}'",
        ]:
            with self.assertRaises(sandbox.SandboxError, msg=bad):
                sandbox.compile_hook(bad)
        fn = sandbox.compile_hook("lambda ctx: len('a' * 1000)")
        self.assertEqual(fn({}), 1000)
        # oversize allocation, inf and overflow are stopped at call time
        for expr in ["lambda ctx: len('a' * 1000000)",
                     "lambda ctx: 1e308 / 1e-308",
                     "lambda ctx: float('inf')"]:
            fn = sandbox.compile_hook(expr)
            with self.assertRaises(sandbox.SandboxError, msg=expr):
                fn({})

    def test_exec_patch_augassign_and_resources_are_blocked(self):
        bad_sources = [
            "s = 'a'\ns *= 5000\nresult = len(s)",
            "s = 'a' * 10\nfor i in [1, 2, 3, 4, 5, 6, 7, 8, 9]:\n    s += s\nresult = len(s)",
            "result = 'a'.join(['b' * 4000, 'c' * 4000])",
            "total = 0\nfor i in 'a' * 200:\n    for j in 'a' * 200:\n        total += 1\nresult = total",
            "result = float('inf')",
            "result = 10 / 1e-300",
            "result = int('9' * 30)",
        ]
        for src in bad_sources:
            with self.assertRaises(sandbox.SandboxError, msg=src):
                sandbox.exec_patch(src, {})
        ns = sandbox.exec_patch("x = 2\ny = 3\nx += y\nresult = x * 4", {})
        self.assertEqual(ns["result"], 20)

    def test_code_patch_runtime_error_disables_patch(self):
        g = make_game("codepatch")
        try:
            wid = g.world_id
            ok, msg = g.rules.add_code_patch(
                'api["set_rule"]("hunger_rate", 0, "before")\n1 / 0', "boom", tick=1)
            self.assertFalse(ok)
            self.assertIn("停用", msg)
            row = g.store.get_patch(wid, "code", g.rules._code_target(None, 'api["set_rule"]("hunger_rate", 0, "before")\n1 / 0'))
            self.assertFalse(row["enabled"])
            # reload must not re-run or restore the disabled patch
            reloaded = RuntimeRules(g.store, wid)
            self.assertEqual(reloaded.get("hunger_rate"), 0)
            self.assertEqual(len(reloaded.code_errors), 0)
        finally:
            g.close()


class TestInputAndCostGuards(unittest.TestCase):
    def setUp(self):
        self.game = make_game("inputs")

    def tearDown(self):
        self.game.close()

    def test_inspect_far_does_not_materialize_chunks(self):
        g = self.game
        before = g.store.conn.execute("SELECT COUNT(*) c FROM nodes").fetchone()["c"]
        tb = g.store.conn.execute("SELECT COUNT(*) c FROM tiles").fetchone()["c"]
        out = run(g, "inspect 1000000000 1000000000")
        self.assertIn("太远", out)
        out = run(g, "inspect -1000000000 -1000000000")
        self.assertIn("太远", out)
        self.assertEqual(g.store.conn.execute("SELECT COUNT(*) c FROM nodes").fetchone()["c"], before)
        self.assertEqual(g.store.conn.execute("SELECT COUNT(*) c FROM tiles").fetchone()["c"], tb)
        # local inspect still works
        out = run(g, f"inspect {g.player.x + 1} {g.player.y}")
        self.assertIn("格子", out)

    def test_oversized_command_is_truncated(self):
        g = self.game
        out = run(g, "do " + "x" * 20000)
        self.assertIn("输入过长", out)
        self.assertLess(len(out), MAX_COMMAND_CHARS * 3)

    def test_effect_cost_floor_but_pure_patch_can_be_free(self):
        g = self.game
        effect_prog = {"effects": [{"op": "set_tile", "dx": 0, "dy": 0, "terrain": "cave"}],
                       "cost_hours": 0}
        self.assertGreaterEqual(g.actions.program_cost(effect_prog), 1)
        self.assertGreaterEqual(g.actions.program_cost(dict(effect_prog, cost_hours=0.5)), 1)
        patch_prog = {"actions": [], "patches": [{"kind": "rule", "key": "hunger_rate", "value": 0}],
                      "cost_hours": 0}
        self.assertEqual(g.actions.program_cost(patch_prog), 0)
        program = g.actions.resolve(g.player, "让所有人不必再进食")
        self.assertEqual(g.actions.program_cost(program), 0)


class TestCorruptSaveJson(unittest.TestCase):
    def test_non_dict_json_fields_do_not_crash(self):
        g = make_game("corruptjson")
        try:
            wid = g.world_id
            conn = g.store.conn
            conn.execute("UPDATE player SET state_json=? WHERE world_id=?", ("[1,2]", wid))
            conn.execute("UPDATE nodes SET data_json=? WHERE world_id=?", ('"abc"', wid))
            conn.execute("UPDATE tiles SET data_json=? WHERE world_id=?", ("[1]", wid))
            conn.execute("UPDATE npcs SET state_json=? WHERE world_id=?", ("123", wid))
            conn.execute("UPDATE objects SET state_json=? WHERE world_id=?", ("true", wid))
            conn.execute("UPDATE worlds SET data_json=? WHERE id=?", ("[]", wid))
            conn.commit()
            g.load_world(wid)
            for line in ("look", "inspect", "wait 1", "auto", "stats"):
                out = run(g, line)
                self.assertIsInstance(out, str)
            nid = g.store.add_npc(wid, g.player.x + 1, g.player.y, "损坏存档测试人", tick=1)
            self.assertIsNotNone(g.store.get_npc(nid))
            self.assertIsNone(g.store.get_npc(999999))
        finally:
            g.close()

    def test_nested_corrupt_sim_and_inventory_do_not_crash(self):
        g = make_game("corruptnested")
        try:
            wid = g.world_id
            conn = g.store.conn
            nid = g.store.add_npc(wid, g.player.x + 1, g.player.y, "邻居", tick=1)
            bad_states = [
                {"sim": {"anger": "bad", "hunger": None, "fatigue": float("inf"),
                         "morale": [1], "warned": "x", "meal_tick": "NaN",
                         "mood_override_tick": "bad", "starving_since": "bad",
                         "mood_override": 5, "goal": 7, "condition": ["x"]}},
                {"sim": ["a", 1]},
                {"sim": 42},
                {"sim": {"anger": float("nan"), "hunger": float("inf")}},
            ]
            for state in bad_states:
                conn.execute("UPDATE npcs SET state_json=?, alive=1, hp=20, hp_max=20, hostile=0 "
                             "WHERE id=?", (json.dumps(state), nid))
                conn.commit()
                g.load_world(wid)
                for line in ("look", "talk 邻居 你好", "talk 邻居 最近怎么样",
                             "attack 邻居", "wait 1", "auto 2"):
                    self.assertIsInstance(run(g, line), str)
            # corrupt nested player state/inventory
            for state in ([1, 2], "bad", {"inventory": ["bad", 1], "skills": "bad"},
                          {"inventory": {"x": "nan", "y": True, "z": -5, "ok": 2}}):
                conn.execute("UPDATE player SET state_json=?, hp=30 WHERE world_id=?",
                             (json.dumps(state), wid))
                conn.commit()
                g.load_world(wid)
                self.assertEqual(g.player.inventory.get("ok", 0) in (0, 2), True)
                self.assertIn(g.actions.inventory(g.player), ("（空）", "okx2"))
                for line in ("look", "stats", "do 捡起地上的石头", "auto 2"):
                    self.assertIsInstance(run(g, line), str)
        finally:
            g.close()


class TestEnglishLeakGuards(unittest.TestCase):
    def setUp(self):
        self.game = make_game("leakguard")
        self.tb = self.game.actions._toolbox()

    def tearDown(self):
        self.game.close()

    def test_strip_english_removes_leaks_but_keeps_allowlist(self):
        from pcg.tokens import english_words, strip_english
        self.assertEqual(strip_english("税刻石壁渗水加剧 more"), "税刻石壁渗水加剧")
        self.assertEqual(strip_english("盐账公字迹剥落，more，无人能识。"),
                         "盐账公字迹剥落，无人能识。")
        kept = strip_english("墙上刻着 NPC 与 HP 的记号，旁边有 could 字样。")
        self.assertIn("NPC", kept)
        self.assertIn("HP", kept)
        self.assertNotIn("could", kept)
        self.assertEqual(english_words(kept), [])

    def test_tool_guards_reject_english_in_story_evolve_dialogue_narrate(self):
        from pcg.tokens import english_words
        tb = self.tb
        # evolve: report/ext field, apply_changes field or nested set, glossary
        bad_evolve = {"tool_calls": [
            {"id": "e1", "name": "report_evolution",
             "arguments": {"summary": "风暴将至",
                           "events": [{"text": "商队带着 more 货物抵达"}]}},
            {"id": "e2", "name": "apply_changes",
             "arguments": {"changes": [{"type": "npc", "name": "甲",
                                         "note": "Border 冲突"}]}},
            {"id": "e3", "name": "apply_changes",
             "arguments": {"changes": [{"type": "nation", "name": "甲",
                                         "set": {"summary": "could 不对"}}]}},
            {"id": "e4", "name": "glossary_add",
             "arguments": {"term": "脚夫", "meaning": "more 挑货短工"}},
        ]}
        data, errs = tb.evolve_to_data(bad_evolve)
        for cid in ("e1", "e2", "e3", "e4"):
            self.assertIn(cid, errs)
            self.assertIn("夹带英文", errs[cid])
        self.assertNotIn("events", data)
        self.assertNotIn("changes", data)
        self.assertNotIn("glossary_add", data)

        good_evolve = {"tool_calls": [
            {"id": "g1", "name": "report_evolution",
             "arguments": {"summary": "风暴将至",
                           "events": [{"text": "商队冒雨抵达渡口"}]}},
            {"id": "g2", "name": "apply_changes",
             "arguments": {"changes": [{"type": "npc", "name": "甲",
                                         "note": "与商队起了争执"}]}},
        ]}
        data, errs = tb.evolve_to_data(good_evolve)
        # no missing-report error because report_evolution was accepted
        self.assertNotIn("g1", errs)
        self.assertNotIn("g2", errs)
        self.assertEqual(data.get("events"), [{"text": "商队冒雨抵达渡口"}])

        # dialogue: memory / relation / quest fields and reply prose
        bad_dialogue = {"content": "我会留意 more 动静。", "tool_calls": [
            {"id": "d1", "name": "remember",
             "arguments": {"kind": "fact", "about": "渡口",
                           "text": "听说 more 有人失踪"}},
            {"id": "d2", "name": "update_relation",
             "arguments": {"kind": "盟友", "value": 1, "note": "他 Border 守信"}},
            {"id": "d3", "name": "update_quest",
             "arguments": {"title": "调查失踪案", "summary": "could 找到线索"}},
        ]}
        data, errs = tb.dialogue_to_data(bad_dialogue)
        for cid in ("d1", "d2", "d3"):
            self.assertIn(cid, errs)
            self.assertIn("夹带英文", errs[cid])
        self.assertIn("回复正文", errs["d1"])
        self.assertEqual(data["memories"], [])
        self.assertEqual(data["relation_changes"], [])
        self.assertEqual(data["action"], "none")

        good_dialogue = {"content": "我会留意渡口的动静。", "tool_calls": [
            {"id": "d4", "name": "remember",
             "arguments": {"kind": "fact", "about": "渡口", "text": "听说渡口有人失踪"}},
            {"id": "d5", "name": "update_relation",
             "arguments": {"kind": "盟友", "value": 1, "note": "他为人守信"}},
            {"id": "d6", "name": "update_quest",
             "arguments": {"title": "调查失踪案", "summary": "去渡口寻找线索"}},
            {"id": "d7", "name": "npc_reaction",
             "arguments": {"mood": "信任", "action": "quest"}},
        ]}
        data, errs = tb.dialogue_to_data(good_dialogue)
        self.assertEqual(errs, {})
        self.assertEqual(len(data["memories"]), 1)
        self.assertEqual(len(data["relation_changes"]), 1)
        self.assertEqual(data["action"], "quest")

        # narrate
        bad_n = {"tool_calls": [{"id": "n1", "name": "narrate_fact",
                                  "arguments": {"fact_id": 1,
                                                "text": "风里带着 more 咸味"}}]}
        lines, errs = tb.narrate_to_lines(bad_n, [1])
        self.assertEqual(lines, [])
        self.assertIn("n1", errs)
        self.assertIn("夹带英文", errs["n1"])
        clean_n = {"tool_calls": [{"id": "n2", "name": "narrate_fact",
                                    "arguments": {"fact_id": 1,
                                                  "text": "风里带着咸湿的海味"}}]}
        lines, errs = tb.narrate_to_lines(clean_n, [1])
        self.assertEqual(errs, {})
        self.assertEqual(lines, [{"i": 1, "text": "风里带着咸湿的海味"}])

        # story
        bad_s = {"tool_calls": [{"id": "s1", "name": "propose_quest",
                                  "arguments": {"title": "渡口疑云",
                                                "summary": "有人失踪",
                                                "objective": "查明真相",
                                                "stakes": "真相 could 救下渔村",
                                                "hint": "问问船夫",
                                                "refs": []}}]}
        data, errs = tb.story_to_data(bad_s)
        self.assertEqual(data, {})
        self.assertIn("s1", errs)
        self.assertIn("stakes", errs["s1"])
        bad_ent = {"tool_calls": [{"id": "s2", "name": "propose_quest",
                                    "arguments": {"title": "渡口疑云",
                                                  "summary": "有人失踪",
                                                  "objective": "查明真相",
                                                  "stakes": "渔村安危",
                                                  "hint": "问问船夫",
                                                  "ensure_entity": [
                                                      {"name": "船夫",
                                                       "role": "渡口 more 船工"}],
                                                  "refs": []}}]}
        data, errs = tb.story_to_data(bad_ent)
        self.assertEqual(data, {})
        self.assertIn("s2", errs)
        self.assertIn("ensure_entity[0].role", errs["s2"])
        clean_s = {"tool_calls": [{"id": "s3", "name": "propose_quest",
                                   "arguments": {"title": "渡口疑云",
                                                 "summary": "有人失踪",
                                                 "objective": "查明真相",
                                                 "stakes": "渔村安危系于一线",
                                                 "hint": "问问船夫",
                                                 "refs": []}}]}
        data, errs = tb.story_to_data(clean_s)
        self.assertEqual(errs, {})
        self.assertEqual(data["title"], "渡口疑云")

        # action narrative prose + JSON-content fallback sanitizer
        bad_a = {"content": "你念了一段 more 咒语。", "tool_calls": [
            {"id": "a1", "name": "set_tile",
             "arguments": {"dx": 0, "dy": 0, "terrain": "grass",
                           "desc": "地面微微震动。"}}]}
        prog, errs = tb.action_to_program(bad_a, self.game.player)
        self.assertIn("a1", errs)
        self.assertIn("叙事正文", errs["a1"])
        clean_a = {"content": "你念完咒语，地面微微震动。", "tool_calls": [
            {"id": "a2", "name": "set_tile",
             "arguments": {"dx": 0, "dy": 0, "terrain": "grass",
                           "desc": "地面微微震动。"}}]}
        prog, errs = tb.action_to_program(clean_a, self.game.player)
        self.assertEqual(errs, {})
        self.assertEqual(len(prog["effects"]), 1)
        raw_prog = {
            "feasible": True,
            "narrative": "风声 more 呼啸，Border 尘土飞扬。",
            "effects": [{"op": "set_tile", "dx": 0, "dy": 0, "terrain": "grass",
                         "desc": "could 地面裂开。", "detail": "more 细缝"}],
            "patches": [{"kind": "rule", "key": "move_cost_hours", "value": 1,
                         "reason": "Border 太慢"}],
        }
        cleaned = self.game.actions._normalize_action(raw_prog)
        self.assertEqual(english_words(cleaned["narrative"]), [])
        self.assertEqual(english_words(cleaned["effects"][0]["desc"]), [])
        self.assertEqual(english_words(cleaned["effects"][0]["detail"]), [])
        self.assertEqual(english_words(cleaned["patches"][0]["reason"]), [])

    def test_evolution_legacy_apply_cleans_persisted_prose(self):
        from pcg.tokens import english_words
        g = self.game
        chunk = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        nid = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "盐工",
                              race="人族", role="灶户", tick=0)
        g.store.commit()
        npc = g.store.get_npc(nid)
        tick = int(g.store.get_world_tick(g.world_id) or 0)
        data = {
            "summary": "云雾 more 翻滚",
            "history": "could 旧事重提",
            "weather": "more 晴",
            "events": [{"text": "山道 more 塌方", "kind": "event"},
                       {"text": "Border 封锁", "kind": "event"}],
            "changes": [
                {"type": "npc", "name": npc["name"], "status": "more 疲惫",
                 "note": "Border 冲突"},
                {"type": "memory", "name": npc["name"], "kind": "fact",
                 "text": "could 传闻", "about": ""},
                {"type": "tile", "x": g.player.x, "y": g.player.y,
                 "terrain": "grass", "desc": "more 湿润", "detail": "Border 苔藓"},
            ],
            "glossary_add": {"term": "脚夫", "meaning": "more 短工"},
        }
        g.evolution._apply(LOD_CHUNK, chunk, tick, data)
        row = g.store.get_node(g.world_id, LOD_CHUNK, chunk["x"], chunk["y"])
        self.assertEqual(english_words(row.get("summary") or ""), [])
        nd = row.get("data") or {}
        self.assertEqual(english_words(nd.get("history") or ""), [])
        self.assertEqual(english_words(nd.get("weather") or ""), [])
        for e in g.store.recent_events(g.world_id, lods=[LOD_CHUNK], limit=10):
            self.assertEqual(english_words(e.get("summary") or ""), [])
        npc2 = g.store.get_npc(nid)
        self.assertEqual(english_words(npc2.get("status") or ""), [])
        self.assertEqual(english_words((npc2.get("state") or {}).get("last") or ""), [])
        for m in g.store.npc_memories(nid, limit=5):
            self.assertEqual(english_words(m.get("text") or ""), [])
            self.assertEqual(english_words(m.get("about") or ""), [])
        tile = g.store.get_tile(g.world_id, g.player.x, g.player.y)
        self.assertEqual(english_words(tile.get("desc") or ""), [])
        self.assertEqual(english_words((tile.get("data") or {}).get("detail") or ""), [])
        world = g.store.get_world(g.world_id)
        gl = (world.get("data") or {}).get("glossary") or {}
        if "脚夫" in gl:
            self.assertEqual(english_words(gl["脚夫"]), [])

    def test_fact_lines_and_mock_narration_are_pure_chinese(self):
        from pcg import prompts
        from pcg.tokens import english_words
        for data in (
            {"action": "foraged", "actor": "甲", "terrain": "grass"},
            {"action": "witnessed_kill", "actor": "甲", "killer": "旅人",
             "victim": "乙", "victim_id": 2},
            {"action": "generated", "lod": 3, "name": "落雁渡"},
        ):
            line = prompts.fact_to_chinese({"tick": 6, "data": data})
            self.assertIn("第1天06时", line)
            self.assertEqual(english_words(line), [], line)
        terrain_line = prompts.fact_to_chinese(
            {"tick": 6, "data": {"action": "foraged", "actor": "甲", "terrain": "grass"}})
        self.assertIn("地形", terrain_line)
        self.assertIn("草甸", terrain_line)

        g = make_game("leakguard_mocknarr")
        try:
            eid = g.store.add_event(
                g.world_id, 7, 3, None, g.player.x, g.player.y, "sim", "",
                {"action": "foraged", "actor": "甲", "terrain": "grass"},
                source="engine")
            g.store.commit()
            g.narrator.narrate_pending(limit=12)
            row = g.store.get_event(eid)
            self.assertTrue(row["summary"], "mock narration must persist a summary")
            self.assertEqual(english_words(row["summary"]), [])
            self.assertIn("草甸", row["summary"])
        finally:
            g.close()

    def test_partial_narrate_success_survives_empty_tool_retry(self):
        g = self.game
        pending = g.store.pending_events(g.world_id, limit=12)
        self.assertGreaterEqual(len(pending), 2)
        first_id, second_id = int(pending[0]["id"]), int(pending[1]["id"])

        class StubLLM:
            native_tools = True
            backend_name = "mock"

            def __init__(self):
                self.tasks = []

            def chat_tools(self, msgs, tools, **kw):
                self.tasks.append(kw.get("task"))
                if len(self.tasks) == 1:
                    return {"content": "", "tool_calls": [
                        {"id": "ok", "name": "narrate_fact",
                         "arguments": {"fact_id": first_id, "text": "盐井边起了薄雾，井绳轻响。"}},
                        {"id": "bad", "name": "narrate_fact",
                         "arguments": {"fact_id": second_id, "text": "井绳 more 轻响"}},
                    ]}
                # Retry comes back entirely rejected: the valid first line
                # must survive instead of being replaced by an empty list.
                return {"content": "", "tool_calls": [
                    {"id": "bad2", "name": "narrate_fact",
                     "arguments": {"fact_id": second_id, "text": "井绳 still 轻响"}},
                ]}

            def json(self, msgs, **kw):
                return {"lines": []}

        stub = StubLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            g.narrator.narrate_pending(limit=12)
        finally:
            g.narrator.llm = orig
        self.assertEqual(stub.tasks[:2], ["narrate", "narrate"])
        row = g.store.get_event(first_id)
        self.assertEqual(row["summary"], "盐井边起了薄雾，井绳轻响。")

    def test_narrative_retries_leak_and_sanitizes_persisted_prose(self):
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)
        if not npc:
            nid = g.store.add_npc(g.world_id, g.player.x, g.player.y + 1, "船夫",
                                  race="人族", role="渡工", tick=0)
            g.store.commit()
            npc = [g.store.get_npc(nid)]
        npc = npc[0]

        class StubLLM:
            native_tools = True
            backend_name = "mock"

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                if len(self.calls) == 1:
                    return {"content": "你来得 more 正好。", "tool_calls": [
                        {"id": "c1", "name": "remember",
                         "arguments": {"kind": "fact", "text": "他 Border 来了"}}]}
                return {"content": "你来得正好，坐吧。", "tool_calls": [
                    {"id": "c2", "name": "remember",
                     "arguments": {"kind": "fact", "text": "他今天来了渡口"}}]}

            def json(self, msgs, **kw):
                return {"lines": [{"i": i, "text": "风声鹤唳 more 不止"}
                                  for i in range(20)]}

        stub = StubLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            result = g.narrator.talk(g.player, npc, "你好")
            # first answer rejected for English reply + memory -> retried clean
            self.assertEqual(result["reply"], "你来得正好，坐吧。")
            self.assertEqual(len(stub.calls), 2)
            tool_msgs = [m for m in stub.calls[1] if m.get("role") == "tool"]
            self.assertTrue(any("夹带英文" in m["content"] for m in tool_msgs))

            # narrate (legacy JSON path): both attempts leaky -> storage
            # boundary strips the English token before persisting
            stub.native_tools = False
            tick = int(g.store.get_world_tick(g.world_id) or 0)
            eid = g.store.add_event(g.world_id, tick, 3, None, g.player.x, g.player.y,
                                    "engine", "", {"action": "weather"}, source="engine")
            g.store.commit()
            pending = g.narrator.narrate_pending(limit=12)
            self.assertGreaterEqual(pending, 1)
            row = g.store.conn.execute("SELECT summary FROM events WHERE id=?",
                                       (eid,)).fetchone()
            self.assertEqual(row["summary"], "风声鹤唳 不止")
        finally:
            g.narrator.llm = orig


class TestMalformedToolPayloads(unittest.TestCase):
    def setUp(self):
        self.game = make_game("malformed")
        self.tb = self.game.actions._toolbox()

    def tearDown(self):
        self.game.close()

    def test_toolbox_ignores_malformed_call_containers(self):
        g = self.game
        for resp in ({"tool_calls": "x"}, {"tool_calls": {"a": 1}},
                     {"tool_calls": [None, "x", 3, []]}, None, []):
            prog, errs = self.tb.action_to_program(resp, g.player)
            self.assertFalse(prog["feasible"])
            self.assertEqual(errs, {})
            self.assertEqual(self.tb.evolve_to_data(resp), ({}, {}))
            data, _ = self.tb.dialogue_to_data(resp)
            self.assertEqual(data["action"], "none")
            self.assertEqual(self.tb.narrate_to_lines(resp, [1])[0], [])
            self.assertEqual(self.tb.story_to_data(resp), ({}, {}))
            self.assertEqual(self.tb.feedback_messages([], resp, {"x": "e"}), [])

    def test_extreme_numeric_and_string_values_are_rejected_cleanly(self):
        g = self.game
        inf = float("inf")
        nan = float("nan")
        resp = {"tool_calls": [
            {"id": "a", "name": "update_relation", "arguments": {"kind": "盟友", "value": inf}},
            {"id": "b", "name": "update_relation", "arguments": {"kind": "盟友", "value": nan}},
        ]}
        data, errs = self.tb.dialogue_to_data(resp)
        self.assertEqual(len(data["relation_changes"]), 2)
        self.assertTrue(all(r["value"] == 0 for r in data["relation_changes"]))
        self.assertEqual(errs, {})

        lines, errs = self.tb.narrate_to_lines(
            {"tool_calls": [{"id": "a", "name": "narrate_fact",
                             "arguments": {"fact_id": inf, "text": "x"}}]}, [1])
        self.assertEqual(lines, [])
        self.assertIn("a", errs)

        data, errs = self.tb.story_to_data(
            {"tool_calls": [{"id": "a", "name": "propose_quest",
                             "arguments": {"title": "任务", "refs": 7,
                                           "ensure_entity": True}}]})
        self.assertEqual(data["refs"], [])
        self.assertEqual(data["ensure_entity"], [])
        self.assertEqual(errs, {})

        # a tool call with only a bare list / wrong keys must be rejected so the
        # narrator's feedback round can ask for a proper object with a title
        data, errs = self.tb.story_to_data(
            {"tool_calls": [{"id": "bad", "name": "propose_quest",
                             "arguments": {"value": [{"kind": "npc", "name": "甲"}]}}]})
        self.assertEqual(data, {})
        self.assertIn("bad", errs)

        # NaN / inf cost and surrogate code are rejected, not crashed on
        bad = {"tool_calls": [
            {"id": "a", "name": "set_cost_hours", "arguments": {"cost_hours": nan}},
            {"id": "b", "name": "apply_code", "arguments": {"source": "x = 1\n# \ud800"}},
            {"id": "c", "name": "apply_rule", "arguments": {"key": "move_cost_hours",
                                                             "value": "inf"}},
        ]}
        prog, errs = self.tb.action_to_program(bad, g.player)
        self.assertEqual(set(errs), {"a", "b", "c"})
        self.assertEqual(prog["patches"], [])
        self.assertNotIn("cost_hours", prog)

    def test_action_english_leak_is_rejected_and_retried(self):
        g = self.game

        class StubLLM:
            native_tools = True

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                if len(self.calls) == 1:
                    return {"content": "你蹲下细看地面。", "tool_calls": [
                        {"id": "c1", "name": "set_tile",
                         "arguments": {"dx": 0, "dy": 0, "terrain": "grass",
                                       "desc": "像是 recently 拖过沉重的货箱。"}}]}
                return {"content": "你蹲下细看，雪地上有木板拖拽的平行压痕。", "tool_calls": [
                    {"id": "c2", "name": "set_tile",
                     "arguments": {"dx": 0, "dy": 0, "terrain": "grass",
                                   "desc": "雪地上有木板拖拽的平行压痕，露出底下冻土。"}}]}

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        try:
            program = g.actions.resolve(g.player, "细看脚下的地面")
        finally:
            g.actions.llm = orig
        self.assertEqual(len(stub.calls), 2)
        tool_msgs = [m for m in stub.calls[1] if m.get("role") == "tool"]
        self.assertTrue(any("被拒绝" in m["content"] and "recently" in m["content"]
                            for m in tool_msgs))
        self.assertEqual(len(program["effects"]), 1)
        desc = program["effects"][0]["desc"]
        self.assertNotIn("recently", desc)
        self.assertIn("压痕", desc)

        # allowlisted acronyms and ASCII register_action.name are not leaks
        ok = {"content": "你记下了动作。", "tool_calls": [
            {"id": "t", "name": "set_tile",
             "arguments": {"dx": 1, "dy": 0, "terrain": "grass",
                           "desc": "地上有 NPC 与 HP 的刻痕，雪水已结冰。"}},
            {"id": "r", "name": "register_action",
             "arguments": {"name": "inspect_ground", "title": "查看地面",
                           "description": "细看脚下的地面"}}]}
        prog, errs = self.tb.action_to_program(ok, g.player)
        self.assertEqual(errs, {})
        self.assertEqual(len(prog["effects"]), 1)
        self.assertEqual(prog["new_action"]["name"], "inspect_ground")

    def test_sandbox_rejects_surrogate_source_and_expr(self):
        with self.assertRaises(sandbox.SandboxError):
            sandbox.compile_hook("lambda ctx: '\ud800'")
        self.assertIsNotNone(sandbox.validate_code("x = '\ud800'", extra_names=set()))
        with self.assertRaises(sandbox.SandboxError):
            sandbox.exec_patch("x = '\ud800'", {})

    def test_llm_layer_sanitizes_surrogates_before_encode(self):
        import json
        from pcg import llm as llm_mod
        from pcg.config import load_config
        cfg = load_config(None, {"llm": {"mock": True, "cache": False}})
        client = llm_mod.LLMClient(cfg)
        # keys must hash even when a caller hands over lone surrogates
        key = client._key([{"role": "user", "content": "a\ud800b"}], "t", 10, 0.5)
        self.assertEqual(len(key), 64)
        parsed = llm_mod._parse_tool_calls([
            {"id": "c\ud800", "name": "set_tile",
             "arguments": {"text": "bad\ud800text"}}])
        self.assertEqual(parsed[0]["arguments"]["text"], "badtext")
        cleaned = llm_mod._clean_json_obj({"k\ud800": ["v\udfff"]})
        json.dumps(cleaned, ensure_ascii=False).encode("utf-8")

    def test_evolve_extreme_ids_and_event_log_is_bounded(self):
        g = self.game
        inf = float("inf")
        data, errs = self.tb.evolve_to_data({"tool_calls": [{
            "id": "c", "name": "apply_changes",
            "arguments": {"changes": [
                {"type": "npc", "id": inf},
                {"type": "object", "id": inf, "destroyed": True},
                {"type": "new_npc", "x": inf, "y": 0, "name": "坏坐标"},
                {"type": "new_object", "x": inf, "y": 0, "kind": "rock"},
            ]}}]})
        self.assertEqual(len(data["changes"]), 4)

        wid = g.world_id
        for i in range(4500):
            g.store.add_event(wid, i, 3, None, g.player.x, g.player.y, "bulk", "x")
        g.store.commit()
        count = g.store.conn.execute(
            "SELECT COUNT(*) c FROM events WHERE world_id=?", (wid,)).fetchone()["c"]
        self.assertLessEqual(count, 4128)



class TestDestroyPreservesIdentity(unittest.TestCase):
    def setUp(self):
        self.game = make_game("destroy_identity")

    def tearDown(self):
        self.game.close()

    def test_destroy_keeps_kind_and_never_blanks_desc(self):
        g = self.game
        t = pick_tile(g, free=True)
        x, y = t["x"], t["y"]
        oid = g.store.add_object(g.world_id, x, y, "plant", "老枣树",
                                 "路边一棵老枣树，树皮干裂。", tick=1)
        g.store.commit()
        g.store.destroy_object(oid, tick=42)
        row = g.store.get_object(oid)
        self.assertEqual(row["kind"], "plant")
        self.assertEqual(row["alive"], 0)
        self.assertIn("原为", row["desc"])
        self.assertIn("老枣树", row["desc"])
        # A second destruction with no desc also cannot blank an empty-desc row.
        oid2 = g.store.add_object(g.world_id, x, y, "building", "废屋", "", tick=1)
        g.store.commit()
        g.store.destroy_object(oid2, tick=50)
        row2 = g.store.get_object(oid2)
        self.assertEqual(row2["kind"], "building")
        self.assertIn("残迹", row2["desc"])

class TestLongRunProtocolFixes(unittest.TestCase):
    """Regressions from the real long-run QA: truncation, nested changes,
    two-phase evolution follow-up, and never-silent dialogue memory."""

    def setUp(self):
        self.game = make_game("longrun")
        self.tb = self.game.actions._toolbox()

    def tearDown(self):
        self.game.close()

    def test_chat_tools_retries_truncated_tool_call_with_bigger_budget(self):
        from pcg.llm import ChatResponse
        from pcg.toolbox import tools_for_task
        g = self.game
        budgets = []
        first = ChatResponse(
            "", [{"id": "c1", "name": "report_evolution",
                  "arguments": {"_raw": '{"summary":"半截'}}], "length")
        second = ChatResponse(
            "", [{"id": "c2", "name": "report_evolution",
                  "arguments": {"summary": "风停了",
                                "events": [{"text": "云散见日"}]}}],
            "tool_calls")

        def fake_invoke(messages, max_tokens, temperature, json_mode,
                        tools=None, tool_choice=None):
            budgets.append(max_tokens)
            return first if len(budgets) == 1 else second

        orig = g.llm._invoke
        g.llm._invoke = fake_invoke
        try:
            res = g.llm.chat_tools([{"role": "user", "content": "推演"}],
                                   tools_for_task("evolve_chunk"),
                                   task="evolve_probe", max_tokens=768)
        finally:
            g.llm._invoke = orig
        self.assertEqual(len(budgets), 2)
        self.assertEqual(budgets[0], 768)
        self.assertGreaterEqual(budgets[1], 1536)
        self.assertEqual(res["tool_calls"][0]["id"], "c2")
        self.assertNotIn("_raw", res["tool_calls"][0]["arguments"])

    def test_chat_tools_keeps_longer_prose_when_no_valid_tool_call(self):
        from pcg.llm import ChatResponse
        from pcg.toolbox import tools_for_task
        g = self.game
        responses = [
            ChatResponse("短分析", [], "length"),
            ChatResponse("第二次预算足够，完整分析写完了。", [], "length"),
        ]

        def fake_invoke(messages, max_tokens, temperature, json_mode,
                        tools=None, tool_choice=None):
            return responses.pop(0)

        orig = g.llm._invoke
        g.llm._invoke = fake_invoke
        try:
            res = g.llm.chat_tools([{"role": "user", "content": "推演"}],
                                   tools_for_task("evolve_chunk"),
                                   task="evolve_probe", max_tokens=768)
        finally:
            g.llm._invoke = orig
        self.assertEqual(res["content"], "第二次预算足够，完整分析写完了。")
        self.assertEqual(res["tool_calls"], [])

    def test_nested_report_changes_are_validated_and_normalized(self):
        data, errors = self.tb.evolve_to_data({"tool_calls": [
            {"id": "r1", "name": "report_evolution", "arguments": {
                "summary": "石磨裂开",
                "events": [{"text": "石磨被风掀翻，裂成两半。"}],
                "changes": [
                    {"type": "object", "id": 1, "note": "石磨裂成两半"},
                    {"type": "relation", "a_kind": "NPC", "a_name": "甲",
                     "b_kind": "npc", "b_name": "乙", "kind": "敌对",
                     "value": "9", "note": "争水"},
                ]}},
        ]})
        self.assertEqual(errors, {})
        self.assertEqual(data["summary"], "石磨裂开")
        self.assertEqual(len(data["changes"]), 2)
        obj_ch, rel_ch = data["changes"]
        self.assertEqual(obj_ch["desc"], "石磨裂成两半")
        self.assertEqual(rel_ch["a_kind"], "npc")
        self.assertEqual(rel_ch["value"], 5)

        # malformed entries are rejected with explicit Chinese reasons
        bad, errs = self.tb.evolve_to_data({"tool_calls": [
            {"id": "r2", "name": "report_evolution", "arguments": {
                "summary": "风起", "changes": [
                    {"type": "relation", "a_kind": "npc", "a_name": "甲",
                     "b_kind": "npc", "b_name": "乙", "value": "很坏"},
                    {"type": "relation", "a_kind": "npc", "a_name": "甲",
                     "b_kind": "npc", "b_name": "乙", "kind": "敌对",
                     "value": "很坏"},
                    {"type": "object", "id": 2, "destroyed": False,
                     "reason": "没有状态"},
                    {"type": "object", "note": "缺编号"},
                ]}},
        ]})
        self.assertIn("r2", errs)
        self.assertIn("kind", errs["r2"])
        self.assertIn("整数", errs["r2"])
        self.assertIn("缺少 id", errs["r2"])
        self.assertIn("没有有效字段", errs["r2"])
        self.assertNotIn("changes", bad)

        # truncated report JSON and report-less apply_changes
        _data, errs = self.tb.evolve_to_data({"tool_calls": [
            {"id": "r3", "name": "report_evolution",
             "arguments": {"_raw": '{"summary":"断'}}]})
        self.assertIn("截断", errs["r3"])
        d, errs = self.tb.evolve_to_data({"tool_calls": [
            {"id": "a1", "name": "apply_changes",
             "arguments": {"changes": [{"type": "npc", "name": "甲",
                                        "note": "受了伤"}]}}]})
        self.assertIn("__missing_report__", errs)
        self.assertEqual(len(d["changes"]), 1)
        _d2, errs2 = self.tb.evolve_to_data({"tool_calls": [
            {"id": "a2", "name": "apply_changes",
             "arguments": {"changes": [{"type": "npc", "name": "甲",
                                        "note": "受了伤"}]}}]},
            require_report=False)
        self.assertNotIn("__missing_report__", errs2)

    def test_evolve_followup_elicits_changes_and_merges_events(self):
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        oid = g.store.add_object(g.world_id, g.player.x, g.player.y, "rock",
                                 "旧石磨", "石磨完好，槽里积着雨水。", tick=0)
        g.store.commit()

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.msgs = []
                self.tool_names = []
                self.tasks = []

            def chat_tools(self, messages, tools, **kw):
                self.msgs.append([dict(m) for m in messages])
                self.tool_names.append(sorted(
                    t["function"]["name"] for t in tools))
                self.tasks.append(kw.get("task"))
                if len(self.msgs) == 1:
                    return {"content": "", "tool_calls": [
                        {"id": "r1", "name": "report_evolution", "arguments": {
                            "summary": "石磨旁起了一阵怪风。",
                            "events": [{"kind": "weather",
                                        "text": "怪风吹翻石磨，磨盘裂成两半。"}],
                            "changes": []}}]}
                return {"content": "", "tool_calls": [
                    {"id": "a1", "name": "apply_changes", "arguments": {
                        "changes": [{"type": "object", "id": oid,
                                     "desc": "石磨被风掀翻，裂成两半。"}]}}]}

            def json(self, messages, **kw):
                return {}

        stub = StubLLM()
        orig = g.evolution.llm
        g.evolution.llm = stub
        try:
            g.evolution.evolve_scope(3, node, 12, g.player.x, g.player.y,
                                     elapsed_hours=6)
        finally:
            g.evolution.llm = orig
        self.assertEqual(len(stub.msgs), 2)
        self.assertEqual(stub.tool_names[1], ["apply_changes"])
        self.assertEqual(stub.tasks[1], "evolve_chunk_changes")
        roles = [m.get("role") for m in stub.msgs[1]]
        self.assertIn("tool", roles)
        self.assertTrue(any("已接受：report_evolution 已记录" in str(m.get("content"))
                            for m in stub.msgs[1] if m.get("role") == "tool"))
        self.assertIn("apply_changes", stub.msgs[1][-1]["content"])
        obj = g.store.get_object(oid)
        self.assertIn("裂成两半", obj["desc"])
        self.assertIn("原为", obj["desc"])
        after = g.store.get_node(g.world_id, LOD_CHUNK, node["x"], node["y"])
        self.assertEqual(after["summary"], "石磨旁起了一阵怪风。")

    def test_catchup_event_stamps_respect_explicit_day_wording(self):
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        produced = g.evolution._apply(3, node, 412, {"events": [
            {"kind": "weather", "text": "第12天，暴风雪摧毁了村口土墙。"},
            {"kind": "event", "text": "第15天，井水彻底冻结。"},
            {"kind": "wildlife", "text": "野兔啃断了最后一根麦秆。"},
        ]}, elapsed_hours=400)
        by_text = {ev["summary"]: ev for ev in produced}
        first = by_text["第12天，暴风雪摧毁了村口土墙。"]
        second = by_text["第15天，井水彻底冻结。"]
        third = by_text["野兔啃断了最后一根麦秆。"]
        self.assertGreaterEqual(first["tick"] // 24 + 1, 12)
        self.assertGreaterEqual(second["tick"] // 24 + 1, 15)
        self.assertEqual(third["tick"] // 24 + 1, 14)  # plain event keeps its spread slot
        for ev in produced:
            self.assertLessEqual(ev["tick"], 412)

    def test_duplicate_event_text_same_tick_is_recorded_once(self):
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        text = "第3天，枯井又响了一声。"
        batch = {"events": [{"kind": "event", "text": text},
                            {"kind": "event", "text": text}]}
        first = g.evolution._apply(3, node, 72, batch)
        second = g.evolution._apply(3, node, 72, batch)
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        row = g.store.conn.execute(
            "SELECT COUNT(*) c FROM events WHERE world_id=? AND tick=72 AND summary=?",
            (g.world_id, text)).fetchone()
        self.assertEqual(row["c"], 1)

    def test_evolve_plain_content_bare_event_list_is_recovered(self):
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)

        class BareListLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = 0

            def chat_tools(self, messages, tools, **kw):
                self.calls += 1
                if self.calls == 1:
                    return {"content": json.dumps([
                        {"text": "夜里一场霜冻，瓦檐全白了。", "kind": "weather"},
                    ], ensure_ascii=False), "tool_calls": []}
                return {"content": "", "tool_calls": []}

            def json(self, messages, **kw):
                return {}

        stub = BareListLLM()
        orig = g.evolution.llm
        g.evolution.llm = stub
        try:
            produced = g.evolution.evolve_scope(
                3, node, 12, g.player.x, g.player.y, elapsed_hours=6)
        finally:
            g.evolution.llm = orig
        self.assertGreaterEqual(len(produced), 1)
        self.assertTrue(any("霜冻" in json.dumps(ev, ensure_ascii=False)
                            for ev in produced), produced)

    def test_dialogue_without_remember_tool_still_stores_chinese_memory(self):
        from pcg.tokens import english_words
        from pcg.observe import build_archive_material
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)[0]

        class SilentRememberLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def chat_tools(self, messages, tools, **kw):
                return {"content": "这里一向平静，没有怪事。", "tool_calls": [
                    {"id": "r1", "name": "npc_reaction",
                     "arguments": {"mood": "平静", "action": "none"}}]}

            def json(self, messages, **kw):
                return {}

        stub = SilentRememberLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            res = g.narrator.talk(g.player, npc, "最近村里怎么样？")
        finally:
            g.narrator.llm = orig
        self.assertEqual(res["reply"], "这里一向平静，没有怪事。")
        mems = g.store.npc_memories(npc["id"], limit=5)
        self.assertEqual(len(mems), 1)
        self.assertIn("最近村里怎么样", mems[0]["text"])
        self.assertIn("这里一向平静", mems[0]["text"])
        self.assertEqual(english_words(mems[0]["text"]), [])

        # raw engine memories and pending engine facts must read as Chinese
        wid = g.world_id
        g.store.add_memory(
            wid, npc["id"], 0, "grudge",
            "action=witnessed_kill killer=旅人 victim=马夫老钱 relation=stranger",
            about="")
        g.store.add_event(wid, 2, 3, None, g.player.x, g.player.y, "sim", "",
                          {"action": "collapsed", "actor": "石磨"},
                          source="engine")
        g.store.commit()
        digest = g.narrator.npc_memory_digest(npc)
        self.assertIn("目击凶案", digest)
        self.assertIn("旅人", digest)
        self.assertIn("陌生人", digest)
        for raw_token in ("action=", "killer=", "stranger", "attacker="):
            self.assertNotIn(raw_token, digest)
        material = build_archive_material(g)
        for raw_token in ("action=", "killer=", "stranger=", "collapsed",
                          "未叙述的引擎事实"):
            self.assertNotIn(raw_token, material)
        self.assertIn("力竭昏倒", material)

    def test_legacy_malformed_dialogue_payload_does_not_crash(self):
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)[0]

        class LegacyBadLLM:
            native_tools = False
            backend_name = "http"
            mock = False

            def json(self, messages, **kw):
                if kw.get("task") == "dialogue":
                    return {
                        "reply": "我没事。", "mood": "calm", "action": "quest",
                        "action_data": "坏数据",
                        "memories": {"not": "a list"},
                        "relation_changes": [
                            {"kind": "友好", "value": "很好", "note": "x"},
                            {"kind": "盟友", "value": True, "note": "y"},
                            None,
                        ],
                    }
                return ["not", "a", "dict"]

        orig = g.narrator.llm
        g.narrator.llm = LegacyBadLLM()
        try:
            res = g.narrator.talk(g.player, npc, "你还好吗？")
            self.assertEqual(res["reply"], "我没事。")
            self.assertIsNone(g.narrator.current_quest())
            mems = g.store.npc_memories(npc["id"], limit=3)
            self.assertTrue(any("你还好吗" in m["text"] for m in mems))

            # A JSON array / scalar from the legacy backend must not crash
            # consolidation or combat flavour either.
            for _ in range(g.narrator.memory_keep + 2):
                g.store.add_memory(g.world_id, npc["id"], 0, "fact", "旧事一桩", about="")
            g.store.commit()
            self.assertFalse(g.narrator.consolidate_memories(npc))
            self.assertEqual(g.narrator.combat_flavor("玩家", npc["name"], "命中", "村口"), "")
        finally:
            g.narrator.llm = orig

    def test_bare_list_tool_arguments_are_recovered(self):
        from pcg.llm import _parse_tool_calls
        g = self.game
        raw = [{"id": "e1", "function": {
            "name": "report_evolution",
            "arguments": json.dumps([
                {"text": "大雪封路", "kind": "weather"},
                {"text": "村民存粮见底", "kind": "bogus"},
            ], ensure_ascii=False)}}]
        calls = _parse_tool_calls(raw)
        self.assertEqual(calls[0]["arguments"]["value"][0]["text"], "大雪封路")
        data, errors = self.tb.evolve_to_data({"tool_calls": calls})
        self.assertEqual(errors, {})
        self.assertEqual(len(data["events"]), 2)
        self.assertEqual(data["events"][0]["kind"], "weather")
        self.assertEqual(data["events"][1]["kind"], "event")

        # Bare list of change objects is mapped to ``changes``.
        resp_changes = {"tool_calls": [{
            "id": "e2", "name": "report_evolution",
            "arguments": {"value": [
                {"type": "object", "id": 1, "desc": "屋墙塌了一角"}]}}]}
        data2, errors2 = self.tb.evolve_to_data(resp_changes)
        self.assertEqual(errors2, {})
        self.assertEqual(data2["changes"][0]["type"], "object")

        # Bare list for apply_changes maps to its ``changes`` field too.
        resp_apply = {"tool_calls": [{
            "id": "e3", "name": "apply_changes",
            "arguments": {"value": [
                {"type": "object", "id": 1, "destroyed": True}]}}]}
        data3, errors3 = self.tb.evolve_to_data(resp_apply, require_report=False)
        self.assertEqual(errors3, {})
        self.assertEqual(data3["changes"][0]["destroyed"], True)

    def test_relation_and_memory_aliases_fill_from_existing_state(self):
        g = self.game
        g.store.add_npc(g.world_id, g.player.x, g.player.y, "甲", tick=1)
        g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "乙", tick=1)
        g.store.upsert_relation(g.world_id, "npc", "甲", "npc", "乙",
                                kind="盟友", value=3, note="旧交", tick=1)
        g.store.commit()
        data, errors = self.tb.evolve_to_data({"tool_calls": [{
            "id": "r1", "name": "report_evolution", "arguments": {
                "summary": "两人往来如常", "events": [{"text": "甲乙仍常往来。"}],
                "changes": [
                    {"type": "relation", "a_kind": "npc", "a_name": "甲",
                     "b_kind": "npc", "b_name": "乙", "relation_kind": "盟友",
                     "reason": "互相帮衬"},
                    {"type": "memory", "npc": "甲", "kind": "fact",
                     "note": "记得乙送过粮食"},
                    {"type": "memory", "name": "乙", "kind": "fact",
                     "set": {"summary": "听说村口来了生人"}},
                ]}}]})
        self.assertEqual(errors, {})
        changes = data["changes"]
        self.assertEqual(changes[0]["kind"], "盟友")
        self.assertEqual(changes[0]["value"], 3)
        self.assertEqual(changes[0]["note"], "互相帮衬")
        self.assertEqual(changes[1]["text"], "记得乙送过粮食")
        self.assertEqual(changes[2]["text"], "听说村口来了生人")

        # still rejected when no existing edge and no kind is supplied
        _bad, errs = self.tb.evolve_to_data({"tool_calls": [{
            "id": "r2", "name": "report_evolution", "arguments": {
                "summary": "无事", "changes": [
                    {"type": "relation", "a_kind": "npc", "a_name": "甲",
                     "b_kind": "npc", "b_name": "丙", "value": 1}]}}]})
        self.assertIn("kind", errs.get("r2", ""))

    def test_negative_grant_handles_over_and_loot_action_is_not_farmable(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=1)
        apply_program(ctx, {"effects": [
            {"op": "grant", "item": "盐砖", "qty": 2}]})
        self.assertEqual(g.player.inventory.get("盐砖"), 2)
        lines = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "盐砖", "qty": -2},
            {"op": "grant", "item": "糙麦", "qty": 1}]})
        self.assertTrue(any("交出「盐砖」x2" in line for line in lines))
        self.assertNotIn("盐砖", g.player.inventory)
        self.assertEqual(g.player.inventory.get("糙麦"), 1)
        # asking to hand over something not owned must not mint it
        apply_program(ctx, {"effects": [
            {"op": "grant", "item": "盐砖", "qty": -2}]})
        self.assertNotIn("盐砖", g.player.inventory)

        ok, _ = g.actions.learn({
            "name": "search_ruins", "title": "翻找废墟", "cost_hours": 0,
            "effects": [{"op": "grant", "item": "盐砖", "qty": 1}],
        }, tick=1, player=g.player)
        self.assertFalse(ok, "one-way loot grants must not become free replays")
        self.assertIsNone(g.actions.try_learned("翻找废墟", g.player))
        # a real trade (gives and takes) may still be learned and replayed
        ok2, _ = g.actions.learn({
            "name": "barter", "title": "易物", "cost_hours": 0,
            "effects": [
                {"op": "grant", "item": "糙麦", "qty": 1},
                {"op": "grant", "item": "盐砖", "qty": -1}],
        }, tick=1, player=g.player)
        self.assertTrue(ok2)
        self.assertIsNotNone(g.actions.try_learned("易物", g.player))

    def test_chunk_prompt_lists_existing_npcs_and_duplicates_are_skipped(self):
        from pcg import prompts
        g = self.game
        existing = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 60, limit=1)[0]
        task = prompts.chunk_task(1, {"name": "z", "summary": "s", "data": {}},
                                  400, 400, 16,
                                  existing_npcs=[{"name": existing["name"],
                                                  "race": existing.get("race", ""),
                                                  "role": existing.get("role", "")}])
        self.assertIn("附近已有居民", task)
        self.assertIn(existing["name"], task)
        self.assertIn("不得同名", task)

        nid = g.store.upsert_node(g.world_id, LOD_CHUNK, 400, 400, 16, 16,
                                  "chunk", "重复测试地", "测试", {}, None, tick=1)
        g.store.commit()
        node = {"id": nid, "x": 400, "y": 400, "data": {
            "rows": [],
            "npcs": [
                {"x": 1, "y": 1, "name": existing["name"], "role": "分身"},
                {"x": 2, "y": 2, "name": "本地新来客", "role": "货郎"},
            ],
            "features": [],
            "relations": [
                {"a": existing["name"], "b": "本地新来客", "kind": "同乡", "value": 1},
            ],
        }}
        g.wm._materialize_chunk(node)
        names = {n["name"] for n in g.store.list_npcs(g.world_id)}
        self.assertNotIn(existing["name"] + "·2", names)
        self.assertIn("本地新来客", names)
        self.assertEqual(
            len([n for n in g.store.list_npcs(g.world_id)
                 if n["name"] == existing["name"]]), 1)

    def test_evolution_npc_context_translates_engine_memory(self):
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)[0]
        g.store.add_memory(
            g.world_id, npc["id"], 0, "grudge",
            "action=attacked attacker=旅人 damage=5", about="旅人")
        g.store.commit()
        line = g.evolution._npc_line(npc)
        self.assertIn("遭到袭击", line)
        self.assertIn("旅人", line)
        for raw_token in ("action=", "attacker=", "damage="):
            self.assertNotIn(raw_token, line)

    def test_story_accepts_world_glossary_place_without_retry(self):
        g = self.game
        world = g.store.get_world(g.world_id)
        data = dict(world.get("data") or {})
        data["glossary"] = {"灰石修道院": "山中断墙古刹"}
        g.store.update_world(g.world_id, data=data)
        g.store.commit()
        known = g.narrator._story_known()
        self.assertIn("灰石修道院", known["place"])
        valid, _ensure, problems = g.narrator._validate_story_refs(
            {"refs": [{"kind": "place", "name": "灰石修道院"}]})
        self.assertEqual(problems, [])
        self.assertEqual(valid, [{"kind": "place", "name": "灰石修道院"}])
        _v, _e, bad = g.narrator._validate_story_refs(
            {"refs": [{"kind": "place", "name": "凭空捏造之地"}]})
        self.assertTrue(any("凭空捏造之地" in p for p in bad))
        roster = g.narrator.story_roster(g.player)
        self.assertIn("世界专名", roster)
        self.assertIn("灰石修道院", roster)
        g.store.set_story(
            g.world_id, 0, "查访古刹", "去灰石修道院看看。", "active",
            {"refs": [{"kind": "place", "name": "灰石修道院"}]})
        from pcg.observe import audit_deterministic
        findings = audit_deterministic(g)
        self.assertFalse(any(f.get("check") == "ghost_story_ref" for f in findings),
                         findings)

    def test_story_and_dialogue_retries_parse_plain_json_content(self):
        import json
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)[0]

        class JsonRetryLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, messages, tools, **kw):
                task = kw.get("task", "")
                self.calls.append(task)
                if task == "story":
                    if self.calls.count("story") == 1:
                        return {"content": "", "tool_calls": [
                            {"id": "s1", "name": "propose_quest",
                             "arguments": {"summary": "缺少标题"}}]}
                    return {"content": json.dumps({
                        "title": "井边问话", "summary": "向井边的人打听集市的去向。",
                        "objective": "找到集市", "stakes": "错过交易", "hint": "往东走",
                        "refs": [], "ensure_entity": []}, ensure_ascii=False),
                        "tool_calls": []}
                if self.calls.count("dialogue") == 1:
                    return {"content": "", "tool_calls": [
                        {"id": "d1", "name": "remember",
                         "arguments": {"text": ""}}]}
                return {"content": json.dumps({
                    "reply": "路上小心。", "mood": "calm", "action": "none",
                    "memories": [{"kind": "fact", "text": "他提醒我路上小心。"}],
                    "relation_changes": []}, ensure_ascii=False),
                    "tool_calls": []}

            def json(self, messages, **kw):
                return {}

        stub = JsonRetryLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            story = g.narrator.maybe_new_story(g.player, force=True)
            self.assertIsNotNone(story)
            self.assertEqual(story["title"], "井边问话")
            res = g.narrator.talk(g.player, npc, "路上有什么要注意的？")
            self.assertEqual(res["reply"], "路上小心。")
            self.assertTrue(any("路上小心" in m["text"]
                                for m in g.store.npc_memories(npc["id"], limit=3)))
        finally:
            g.narrator.llm = orig


class TestLivePlayDiscoveryFixes(unittest.TestCase):
    """Fixes for gaps found while genuinely playing against the real 9931 model."""

    def setUp(self):
        self.game = make_game("livefix")
        self.tb = self.game.actions._toolbox()

    def tearDown(self):
        self.game.close()

    def test_move_object_effect_and_tool_within_reach_only(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for t in g.store.list_tiles(g.world_id, px - 2, py - 2, px + 2, py + 2):
            x, y = t["x"], t["y"]
            if (x, y) == (px, py) or is_solid(t["terrain"]):
                continue
            if g.store.objects_at(g.world_id, x, y):
                continue
            if g.store.npcs_at(g.world_id, x, y):
                continue
            target = (x, y)
            break
        self.assertIsNotNone(target)
        tx, ty = target
        oid = g.store.add_object(g.world_id, px + 1, py, "creature", "走失的瘦羊",
                                 "一只走失的山羊", solid=0, tick=1)
        g.store.commit()
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [
            {"op": "move_object", "id": oid, "x": tx, "y": ty}]})
        self.assertTrue(any("移动到" in line for line in lines), lines)
        obj = g.store.get_object(oid)
        self.assertEqual((obj["x"], obj["y"]), (tx, ty))

        # A destination farther than MAX_REACH is refused with a visible reason.
        lines2 = apply_program(ctx, {"effects": [
            {"op": "move_object", "id": oid, "dx": 6, "dy": 0}]})
        self.assertTrue(any("超出可达范围" in line for line in lines2), lines2)
        obj = g.store.get_object(oid)
        self.assertEqual((obj["x"], obj["y"]), (tx, ty))

        # The native tool call converts into the same effect op.
        prog, errs = self.tb.action_to_program({"content": "你牵着羊挪到路边。", "tool_calls": [{
            "id": "m1", "name": "move_object",
            "arguments": {"id": oid, "dx": 0, "dy": 0}}]}, g.player)
        self.assertEqual(errs, {})
        self.assertEqual(prog["effects"][0]["op"], "move_object")

    def test_trade_program_is_atomic_and_creature_spawn_actions_are_not_replayable(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=3)
        lines = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "糙麦", "qty": 1},
            {"op": "grant", "item": "盐砖", "qty": -2}]})
        self.assertTrue(any("不够" in line for line in lines), lines)
        self.assertNotIn("糙麦", g.player.inventory,
                         "insufficient payment must abort the whole trade")

        apply_program(ctx, {"effects": [{"op": "grant", "item": "盐砖", "qty": 2}]})
        lines2 = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "糙麦", "qty": 1},
            {"op": "grant", "item": "盐砖", "qty": -2}]})
        self.assertEqual(g.player.inventory.get("糙麦"), 1)
        self.assertNotIn("盐砖", g.player.inventory, lines2)

        # Summoning a creature must not become a learned free replay.
        ok, _ = g.actions.learn({
            "name": "track_animal", "title": "追踪足迹", "cost_hours": 1,
            "effects": [
                {"op": "move_player", "dx": 0, "dy": -2},
                {"op": "create_object", "kind": "creature", "name": "走失的瘦羊",
                 "dx": 0, "dy": 0}],
        }, tick=3, player=g.player)
        self.assertFalse(ok)
        # Legacy saves may already contain one; it must be skipped and hidden.
        g.store.upsert_action(g.world_id, "track_animal", "追踪足迹", "旧存档里的追踪",
                              {"effects": [
                                  {"op": "create_object", "kind": "creature",
                                   "name": "走失的瘦羊"}], "cost_hours": 1}, tick=3)
        g.store.commit()
        self.assertIsNone(g.actions.try_learned("追踪足迹", g.player))
        self.assertFalse(any(a["name"] == "track_animal"
                             for a in g.actions.replayable_actions()))

        # A learned trade targeting a named NPC only replays within reach.
        g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "何婶",
                        role="牧羊妇", tick=3)
        g.store.commit()
        ok2, _ = g.actions.learn({
            "name": "barter", "title": "易物", "cost_hours": 0,
            "effects": [
                {"op": "grant", "item": "糙麦", "qty": 1},
                {"op": "grant", "item": "盐砖", "qty": -1},
                {"op": "set_npc", "name": "何婶", "mood": "安心"}],
        }, tick=3, player=g.player)
        self.assertTrue(ok2)
        self.assertIsNotNone(g.actions.try_learned("易物", g.player))
        far = g.store.find_npc_by_name(g.world_id, "何婶")
        g.store.update_npc(far["id"], x=g.player.x + 10, y=g.player.y)
        g.store.commit()
        self.assertIsNone(g.actions.try_learned("易物", g.player))

    def test_complete_command_and_effect_finish_quest(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        g.store.set_story(g.world_id, 0, "送盐", "把盐送到何婶手里。", "active",
                          {"objective": "把盐送到何婶手里。"})
        g.store.commit()
        out = run(g, "complete 盐砖已交到何婶手中")
        self.assertIn("任务完成", out)
        self.assertIn("送盐", out)
        self.assertIsNone(g.store.current_story(g.world_id))
        hist = g.store.story_history(g.world_id, limit=1)[0]
        self.assertEqual(hist["state"], "done")
        evs = g.store.recent_events(g.world_id, limit=5)
        self.assertTrue(any("任务「送盐」完成" in (e.get("summary") or "")
                            for e in evs))

        # Free-form complete_quest effect + world_misc tool conversion.
        g.store.set_story(g.world_id, 5, "寻羊", "把走失的瘦羊带回。", "active",
                          {"objective": "找到并带回瘦羊。"})
        g.store.commit()
        prog, errs = self.tb.action_to_program({"content": "你把羊牵回何婶身边。",
                                               "tool_calls": [{
                                                   "id": "c1", "name": "world_misc",
                                                   "arguments": {"op": "complete_quest",
                                                                 "text": "把羊牵回何婶身边"}}]},
                                              g.player)
        self.assertEqual(errs, {})
        self.assertEqual(prog["effects"][0]["op"], "complete_quest")
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=6,
                            narrator=g.narrator)
        lines = apply_program(ctx, {"effects": prog["effects"]})
        self.assertTrue(any("任务完成" in line and "寻羊" in line for line in lines), lines)
        self.assertIsNone(g.store.current_story(g.world_id))

    def test_player_action_events_feed_journal_and_evolution_prompt(self):
        from pcg import prompts
        g = self.game
        g._record_player_action({"effects": [{"op": "grant", "item": "糙麦", "qty": 1}]},
                                "你顺着蹄印找到了走失的瘦羊。")
        evs = g.store.events_for_player(
            g.world_id, g.player.x, g.player.y, 2, limit=5)
        self.assertTrue(any(e.get("kind") == "action"
                            and "走失的瘦羊" in (e.get("summary") or "")
                            and e.get("node_id") for e in evs))
        # Explicit event effects are not double-logged.
        before = len(g.store.recent_events(g.world_id, limit=50))
        g._record_player_action({"effects": [{"op": "event", "text": "已记录"}]},
                                "你点燃了篝火。")
        after = len(g.store.recent_events(g.world_id, limit=50))
        self.assertEqual(before, after)
        # Nothing changed (no effects / a failed program) -> no history entry.
        before = len(g.store.recent_events(g.world_id, limit=50))
        g._record_player_action({"effects": []}, "你照做了。")
        g._record_player_action({"effects": [{"op": "move_object", "id": 1}]},
                                "你牵起羊往东走。", ["（目标格超出可达范围，羊没有移动）"])
        self.assertEqual(before, len(g.store.recent_events(g.world_id, limit=50)))
        # Lone set_cost_hours or rejected register_action is not a real action.
        prog, errs = self.tb.action_to_program({
            "content": "你解开草绳牵起羊。",
            "tool_calls": [
                {"id": "c1", "name": "set_cost_hours", "arguments": {"cost_hours": 1}},
                {"id": "c2", "name": "register_action",
                 "arguments": {"name": "lead_sheep", "title": "牵羊", "description": "leading"}},
            ]}, g.player)
        self.assertFalse(prog["feasible"])
        self.assertEqual(prog["effects"], [])
        self.assertIn("c2", errs)
        self.assertEqual(g.actions.program_cost(
            {"effects": [{"op": "move_object", "id": 1, "dx": 0, "dy": 1}]}), 1)

        text = prompts.evolve_task("地块", 1, "地块「坡头」", "", "", "", 8, 2, True,
                                   player_digest="你顺着蹄印找到了走失的瘦羊。",
                                   active_quest="「寻药」把干岩苔交给杜草医救小豆芽")
        self.assertIn("玩家（旅人）已经完成", text)
        self.assertIn("走失的瘦羊", text)
        self.assertIn("不得再写成由 NPC 刚刚抢先完成", text)
        self.assertIn("世界演化不得替玩家提前完成", text)
        self.assertIn("病人未经用药就痊愈", text)
        self.assertIn("不要替玩家虚构上面列表之外的新动作", text)
        self.assertIn("不得说玩家还带着已经交出/用掉的物品", text)
        self.assertIn("x 向东增大、y 向南增大", prompts.EFFECT_OPS_DOC)
        act = prompts.action_task(1, "把羊牵回何婶身边", "旅人", "现场", "空", "",
                                  "", "", prompts.EFFECT_OPS_DOC, prompts.RULE_DOC, "", 24)
        self.assertIn("x 向东增大、y 向南增大", act)
        self.assertIn("move_object", act)
        self.assertIn("烘干", act)
        self.assertIn("complete_quest", prompts.EFFECT_OPS_DOC)
        self.assertIn("fire", prompts.EFFECT_OPS_DOC)

        # A tool call with empty narrative uses the event text instead of
        # inventing "你照做了。" and must NOT trigger a retry that could drop
        # accepted effect calls.
        prog2, errs2 = self.tb.action_to_program({
            "content": "",
            "tool_calls": [{"id": "n1", "name": "world_misc",
                            "arguments": {"op": "event", "text": "火点起来了"}}]},
            g.player)
        self.assertTrue(prog2["feasible"])
        self.assertEqual(errs2, {})
        self.assertEqual(prog2["narrative"], "")
        norm = g.actions._normalize_action(dict(prog2))
        self.assertEqual(norm["narrative"], "")
        self.assertEqual(norm["effects"][0]["op"], "event")
        # Empty prose without an event effect gets a truthful effect summary
        # instead of a blank "你照做了。".
        prog3, errs3 = self.tb.action_to_program({
            "content": "",
            "tool_calls": [
                {"id": "g1", "name": "world_misc",
                 "arguments": {"op": "grant", "item": "受潮的私盐包", "qty": -1}},
                {"id": "g2", "name": "world_misc",
                 "arguments": {"op": "grant", "item": "干盐砖", "qty": 1}},
            ]}, g.player)
        self.assertTrue(prog3["feasible"])
        self.assertEqual(errs3, {})
        self.assertIn("交出「受潮的私盐包」x1", prog3["narrative"])
        self.assertIn("获得「干盐砖」x1", prog3["narrative"])
        self.assertNotIn("你照做了", prog3["narrative"])

    def test_story_roster_surfaces_live_status_over_stale_context(self):
        from pcg import prompts
        g = self.game
        g.store.add_npc(g.world_id, g.player.x + 30, g.player.y, "赵残",
                        role="老戍卒", tick=1)
        g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "近邻",
                        role="路人", tick=1)
        for name, status in (("赵残", "被困废弃菜窖后获救，虚弱不堪"),
                             ("近邻", "重伤昏迷")):
            npc = g.store.find_npc_by_name(g.world_id, name)
            g.store.update_npc(npc["id"], status=status)
        g.store.commit()
        roster = g.narrator.story_roster(
            g.player, context="旧摘要：老戍卒赵残困在冷窖坡废弃菜窖中等人搭救")
        self.assertIn("赵残", roster)
        self.assertIn("被困废弃菜窖后获救", roster)
        self.assertIn("相关人物近况", roster)
        self.assertIn("重伤昏迷", roster)
        txt = prompts.story_task(1, "", "", "", "", geography="旧摘要提到赵残被困",
                                 roster=roster)
        self.assertIn("不得再设计让玩家去救已经获救的人", txt)

    def test_chunk_evolution_digest_and_npc_updates_stay_in_scope(self):
        g = self.game
        ch = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        out_x = ch["x"] - 1
        out_y = ch["y"] + 3
        oid = g.store.add_object(g.world_id, out_x, out_y, "object", "界外石",
                                 "界外之物", solid=0, tick=1)
        g.store.add_npc(g.world_id, out_x, out_y + 1, "界外甲", role="路人", tick=1)
        g.store.add_object(g.world_id, g.player.x, g.player.y, "object", "界内物",
                           "眼前之物", solid=0, tick=1)
        g.store.commit()
        digest = g.evolution._neighbor_digest(LOD_CHUNK, ch)
        self.assertIn("界内物", digest)
        self.assertNotIn(f"#{oid}", digest)
        self.assertNotIn("界外石", digest)
        self.assertNotIn("界外甲", digest)
        npc = g.store.find_npc_by_name(g.world_id, "界外甲")
        g.evolution._apply_change(LOD_CHUNK, ch, 50, {
            "type": "npc", "name": "界外甲", "status": "被隔空改状态"})
        npc = g.store.get_npc(npc["id"])
        self.assertNotEqual(npc.get("status") or "", "被隔空改状态")

    def test_story_text_never_addresses_the_protagonist_as_player(self):
        from pcg import prompts
        g = self.game

        def fake_json(msgs, **kw):
            return {"title": "玩家与盐账",
                    "summary": "玩家之前与何婶有过交易，玩家可以去找她。",
                    "objective": "帮玩家把盐换成糙麦。", "stakes": "玩家失去信誉。",
                    "hint": "玩家可沿灰岭道走。", "refs": [], "ensure_entity": []}

        with mock.patch.object(g.llm, "native_tools", False), \
                mock.patch.object(g.llm, "json", side_effect=fake_json):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertIsNotNone(quest)
        self.assertEqual(quest["title"], "你与盐账")
        self.assertIn("你之前与何婶有过交易", quest["summary"])
        self.assertNotIn("玩家", quest["summary"])
        for k in ("objective", "stakes", "hint"):
            self.assertNotIn("玩家", quest["data"][k])
        txt = prompts.story_task(1, "", "", "", "")
        self.assertIn("禁止在 title、summary、objective、stakes、hint 或人物文本中出现「玩家」二字", txt)
        from pcg.effects import EffectContext, apply_program
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=4)
        lines = apply_program(ctx, {"effects": [{"op": "event", "text": "玩家把盐交了出去"}]})
        self.assertTrue(any("你把盐交了出去" in line for line in lines), lines)
        # world_misc/memory may carry the target as "name" instead of "npc".
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)[0]
        apply_program(ctx, {"effects": [{"op": "memory", "name": npc["name"],
                                         "kind": "fact",
                                         "text": "对方在土堆旁查看过私盐"}]})
        self.assertTrue(any("土堆旁查看过私盐" in (m.get("text") or "")
                            for m in g.store.npc_memories(npc["id"], limit=5)))

    def test_story_ensure_entity_place_becomes_world_object_not_npc(self):
        from pcg.toolbox import tools_for_task
        g = self.game
        tools = tools_for_task("story")
        props = tools[0]["function"]["parameters"]["properties"]["ensure_entity"]
        item_props = props["items"]["properties"]
        self.assertEqual(item_props["kind"]["enum"], ["npc", "object"])
        self.assertIn("desc", item_props)

        def fake_json(msgs, **kw):
            return {
                "title": "落雁坡的带话人",
                "summary": "你要去废弃的旧猎户棚给侯府哨兵带话。",
                "objective": "沿灰岭道北行，到旧猎户棚传口信。",
                "stakes": "口信送不到，村里会失去照应。",
                "hint": "从灰岭道往北走。",
                "refs": [{"kind": "npc", "name": "旧猎户棚"},
                         {"kind": "npc", "name": "侯府哨兵"}],
                "ensure_entity": [
                    {"name": "旧猎户棚", "role": "废弃歇脚点",
                     "appearance": "三根歪斜木柱撑着半塌的草顶，棚内积着枯叶。",
                     "dx": 0, "dy": 1},
                    {"name": "侯府哨兵", "race": "人族", "role": "巡逻兵",
                     "personality": "警惕", "appearance": "皮甲长矛",
                     "dx": 0, "dy": -1},
                ],
            }

        with mock.patch.object(g.llm, "native_tools", False), \
                mock.patch.object(g.llm, "json", side_effect=fake_json):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertIsNotNone(quest)
        self.assertNotIn("旧猎户棚",
                         {n["name"] for n in g.store.list_npcs(g.world_id, alive_only=False)})
        shed = [o for o in g.store.list_objects(g.world_id, alive_only=False, limit=500)
                if o["name"] == "旧猎户棚"]
        self.assertEqual(len(shed), 1)
        self.assertIn(shed[0]["kind"], ("ruin", "building"))
        self.assertLessEqual(max(abs(shed[0]["x"] - g.player.x),
                                 abs(shed[0]["y"] - g.player.y)), 3)
        self.assertEqual((shed[0].get("state") or {}).get("origin"), "story")
        sentry = [n for n in g.store.list_npcs(g.world_id) if n["name"] == "侯府哨兵"]
        self.assertEqual(len(sentry), 1)
        self.assertIn({"kind": "object", "name": "旧猎户棚"}, quest["data"]["refs"])
        self.assertIn({"kind": "npc", "name": "侯府哨兵"}, quest["data"]["refs"])
        self.assertEqual(quest["data"]["entities"], ["旧猎户棚", "侯府哨兵"])
        from pcg.observe import audit_deterministic
        findings = audit_deterministic(g)
        self.assertFalse(any(f.get("check") == "ghost_story_ref" for f in findings),
                         findings)

    def test_story_ensure_object_accepts_explicit_kind_and_desc(self):
        from pcg.narrative import _ensure_entity_kind
        self.assertEqual(_ensure_entity_kind(
            {"kind": "object", "name": "望北哨卡", "desc": "两根木桩架着破旗"},
            "望北哨卡"), "object")
        self.assertEqual(_ensure_entity_kind(
            {"kind": "npc", "name": "传令兵乙", "race": "人族", "role": "信使",
             "personality": "谨慎", "appearance": "风尘仆仆"}, "传令兵乙"), "npc")
        g = self.game
        seen = []

        def fake_json(msgs, **kw):
            seen.append("\n".join(str(m.get("content", "")) for m in msgs))
            return {"title": "哨卡传令", "summary": "去望北哨卡传令。",
                    "objective": "到望北哨卡传令。", "stakes": "军情延误。",
                    "hint": "往北走。",
                    "refs": [{"kind": "object", "name": "望北哨卡"}],
                    "ensure_entity": [{"kind": "object", "name": "望北哨卡",
                                       "desc": "两根木桩架着破旗的路边哨卡",
                                       "dx": 1, "dy": 0}]}

        with mock.patch.object(g.llm, "native_tools", False), \
                mock.patch.object(g.llm, "json", side_effect=fake_json):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertEqual(len(seen), 1)
        self.assertEqual(quest["data"]["refs"], [{"kind": "object", "name": "望北哨卡"}])
        obj = [o for o in g.store.list_objects(g.world_id, alive_only=False, limit=500)
               if o["name"] == "望北哨卡"]
        self.assertEqual(len(obj), 1)
        self.assertFalse(any(n["name"] == "望北哨卡"
                             for n in g.store.list_npcs(g.world_id, alive_only=False)))

    def test_positive_grant_addressed_to_npc_does_not_restore_player_item(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        npc = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "蒋冻指",
                              role="看碑人", tick=1)
        g.store.commit()
        npc_row = g.store.get_npc(npc)
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=6)
        apply_program(ctx, {"effects": [
            {"op": "grant", "item": "热麦粥", "qty": 1}]})
        self.assertEqual(g.player.inventory.get("热麦粥"), 1)
        lines = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "热麦粥", "qty": -1},
            {"op": "grant", "item": "热麦粥", "qty": 1, "name": "蒋冻指"},
        ]})
        self.assertNotIn("热麦粥", g.player.inventory,
                         "a positive grant addressed to an NPC must not refill the player")
        self.assertTrue(any("蒋冻指" in line and "收下" in line for line in lines), lines)
        self.assertFalse(any("获得「热麦粥」" in line for line in lines), lines)
        mem = g.store.npc_memories(npc_row["id"], limit=5)
        self.assertTrue(any("热麦粥" in (m.get("text") or "") for m in mem), mem)
        lines2 = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "糙麦", "qty": 1, "npc": "查无此人"}]})
        self.assertNotIn("糙麦", g.player.inventory)
        self.assertTrue(any("找不到" in line for line in lines2), lines2)

    def test_evolution_status_saying_dead_marks_npc_dead(self):
        g = self.game
        ch = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        cx = ch["x"] + ch["w"] // 2
        cy = ch["y"] + ch["h"] // 2
        g.store.add_npc(g.world_id, cx, cy, "裴三拐", role="退役驿卒", tick=1)
        g.store.add_npc(g.world_id, cx, cy + 1, "伤重甲", role="路人", tick=1)
        g.store.commit()
        npc = g.store.find_npc_by_name(g.world_id, "裴三拐")
        g.evolution._apply_change(LOD_CHUNK, ch, 50, {
            "type": "npc", "name": "裴三拐", "status": "已亡故，葬于断碑背风处"})
        self.assertEqual(int(g.store.get_npc(npc["id"])["alive"]), 0)
        self.assertNotIn("裴三拐", {n["name"] for n in g.store.list_npcs(g.world_id)})
        dying = g.store.find_npc_by_name(g.world_id, "伤重甲")
        g.evolution._apply_change(LOD_CHUNK, ch, 51, {
            "type": "npc", "name": "伤重甲", "status": "重伤昏迷，濒死未亡"})
        self.assertEqual(int(g.store.get_npc(dying["id"])["alive"]), 1)
        self.assertEqual(g.store.get_npc(dying["id"])["status"], "重伤昏迷，濒死未亡")

    def test_move_accepts_e_alias_advertised_in_help(self):
        from pcg.entities import _DIRS
        self.assertEqual(_DIRS.get("e"), (1, 0))
        self.assertEqual(_DIRS.get("东"), (1, 0))

    def test_dialogue_side_quest_does_not_replace_active_main_quest(self):
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 30, limit=1)[0]

        class QuestLLM:
            native_tools = False
            backend_name = "http"
            mock = False

            def json(self, messages, **kw):
                return {
                    "reply": "去找集西头的孙氏问问价。", "mood": "calm",
                    "action": "quest",
                    "action_data": {"quest_title": "盐砖换钱",
                                    "quest_summary": "找孙氏卖盐"},
                }

        orig = g.narrator.llm
        g.narrator.llm = QuestLLM()
        try:
            g.store.set_story(g.world_id, 0, "主线盐账", "把盐送到村里", "active",
                              {"objective": "把盐送到村里"})
            g.store.commit()
            res = g.narrator.talk(g.player, npc, "这盐卖给谁？")
            self.assertIsNone(res["quest"])
            self.assertEqual(g.narrator.current_quest()["title"], "主线盐账")
            self.assertEqual(g.narrator.current_quest()["state"], "active")

            # With no active story a dialogue may still start one.
            g.store.resolve_story(g.narrator.current_quest()["id"], "done")
            g.store.commit()
            res2 = g.narrator.talk(g.player, npc, "再说说卖盐的事？")
            self.assertIsNotNone(res2["quest"])
            self.assertEqual(res2["quest"]["title"], "盐砖换钱")
        finally:
            g.narrator.llm = orig

    def test_relation_with_player_endpoint_is_accepted_and_merged(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "何婶",
                        role="牧羊妇", tick=1)
        g.store.commit()
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=5)
        lines = apply_program(ctx, {"effects": [{
            "op": "relation", "a_kind": "npc", "a_name": "旅人",
            "b_kind": "npc", "b_name": "何婶", "kind": "贸易", "value": 4,
            "note": "公平交易"}]})
        self.assertTrue(any("关系变化" in line for line in lines), lines)
        rows = g.store.relations_for(g.world_id, "npc", "何婶")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["a_name"], rows[0]["b_kind"], rows[0]["b_name"]),
                         ("何婶", "player", g.player.data["name"]))
        # Explicit player kind from either direction merges into the same row.
        lines2 = apply_program(ctx, {"effects": [{
            "op": "relation", "a_kind": "player", "a_name": "旅人",
            "b_kind": "npc", "b_name": "何婶", "kind": "贸易", "value": 5,
            "note": "又做了交易"}]})
        self.assertTrue(any("关系变化" in line for line in lines2), lines2)
        rows = g.store.relations_for(g.world_id, "npc", "何婶")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["value"], 5)
        # Omitted kind/value keep the existing edge instead of resetting to
        # 中立/0, and the output never prints a None kind.
        lines3 = apply_program(ctx, {"effects": [{
            "op": "relation", "a_kind": "npc", "a_name": "何婶",
            "b_kind": "player", "b_name": "旅人"}]})
        self.assertTrue(any("关系变化" in line and "None" not in line for line in lines3),
                        lines3)
        rows = g.store.relations_for(g.world_id, "npc", "何婶")
        self.assertEqual(rows[0]["kind"], "贸易")
        self.assertEqual(rows[0]["value"], 5)
        from pcg import prompts
        self.assertIn("player", prompts.EFFECT_OPS_DOC)

    def test_evolution_prompt_keeps_newest_player_actions_and_fire_kind(self):
        from pcg import prompts
        from pcg.terrain import normalize_kind
        from pcg.toolbox import KIND_ENUM
        g = self.game
        self.assertEqual(normalize_kind("篝火"), "fire")
        self.assertIn("fire", KIND_ENUM)
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        for i in range(8):
            g.store.add_event(g.world_id, 100 + i, 3, node["id"],
                              g.player.x, g.player.y, "action", f"玩家行动第{i}件")
        g.store.commit()

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.msgs = []

            def chat_tools(self, messages, tools, **kw):
                self.msgs.append([dict(m) for m in messages])
                return {"content": "", "tool_calls": [{
                    "id": "r1", "name": "report_evolution",
                    "arguments": {"summary": "风停了。", "events": [], "changes": []}}]}

            def json(self, messages, **kw):
                return {}

        stub = StubLLM()
        orig = g.evolution.llm
        g.evolution.llm = stub
        try:
            g.evolution.evolve_scope(3, node, 200, g.player.x, g.player.y,
                                     elapsed_hours=1)
        finally:
            g.evolution.llm = orig
        self.assertTrue(stub.msgs)
        prompt = str(stub.msgs[0][-1].get("content") or "")
        start = prompt.find("【玩家（旅人）已经完成")
        end = prompt.find("【本层近期历史】", start)
        self.assertGreaterEqual(start, 0)
        block = prompt[start:end]
        self.assertIn("玩家行动第7件", block)
        self.assertIn("玩家行动第2件", block)
        self.assertNotIn("玩家行动第0件", block)
        self.assertNotIn("玩家行动第1件", block)

        # Even scopes without a player action digest must forbid evolving an
        # NPC gift to the player (a zone-level evolution once handed out a
        # "锈铁驿符" the player never received).
        zone_prompt = prompts.evolve_task(
            "zone", 1, "灰岭西段", "", "", "", 12, 2, False)
        self.assertIn("【玩家边界", zone_prompt)
        self.assertIn("不要让任何 NPC 在演化中向玩家递交", zone_prompt)
        q_prompt = prompts.evolve_task(
            "zone", 1, "灰岭西段", "", "", "", 12, 2, False,
            active_quest="「寻药」找干岩苔")
        self.assertIn("不得让 NPC 凭空把过关信物", q_prompt)

    def test_action_meta_planning_narrative_is_replaced(self):
        g = self.game
        self.assertTrue(self.tb._looks_like_meta_action_narrative(
            "我先处理这次行动的各个效果：让旅人向北走，同时生成一块界石。"))
        self.assertFalse(self.tb._looks_like_meta_action_narrative(
            "你蹲下身，把冻硬的泥土一点点扒开。"))
        prog, errs = self.tb.action_to_program({
            "content": "我先处理这次行动的各个效果：让旅人向北走，同时生成一块界石。",
            "tool_calls": [{
                "id": "c1", "name": "move_player", "arguments": {"dx": 0, "dy": -1}}],
        }, g.player)
        self.assertEqual(errs, {})
        self.assertTrue(prog["feasible"])
        self.assertNotIn("我先处理", prog["narrative"])
        self.assertNotIn("各个效果", prog["narrative"])
        self.assertIn("挪了一步", prog["narrative"])
        # Normal second-person prose stays untouched.
        prog2, _ = self.tb.action_to_program({
            "content": "你蹲下身，把冻硬的泥土一点点扒开，露出下面的碎石。",
            "tool_calls": [{
                "id": "c2", "name": "set_tile",
                "arguments": {"terrain": "grass", "dx": 0, "dy": 0}}],
        }, g.player)
        self.assertEqual(prog2["narrative"], "你蹲下身，把冻硬的泥土一点点扒开，露出下面的碎石。")

    def test_narrate_clamps_invented_era_year(self):
        from pcg import prompts
        g = self.game
        g.store.update_world(g.world_id, era="定和")
        fixed = g.narrator._fix_chronicle_year(
            "定和九年秋，第九天清晨六时，钱三闷因力竭疲惫昏倒在地。")
        self.assertEqual(fixed, "定和元年秋，第九天清晨六时，钱三闷因力竭疲惫昏倒在地。")
        self.assertEqual(g.narrator._fix_chronicle_year("定和元年秋，村口起风。"),
                         "定和元年秋，村口起风。")
        self.assertIn("严禁自编", prompts.narrate_task(1, "纪元：定和", "1: 第9天08时 某人昏倒"))

    def test_evolution_skips_near_duplicate_events_across_ticks(self):
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        old_text = "蒋冻指喝完热麦粥后继续觅食，饥饿感稍缓但疲惫依旧"
        g.store.add_event(g.world_id, 46, 3, node["id"], g.player.x, g.player.y,
                          "event", old_text)
        g.store.commit()
        before = len(g.store.recent_events(g.world_id, limit=200))
        created = g.evolution._apply(3, node, 50, {
            "summary": "驿站废墟又过了一夜。",
            "events": [
                {"kind": "event",
                 "text": "蒋冻指喝完热麦粥后，继续在断碑旁觅食，饥饿感稍缓却依然疲惫"},
                {"kind": "wildlife", "text": "枯榆桩上的寒鸦忽然受惊飞离残枝"},
            ],
            "changes": [],
        }, elapsed_hours=1)
        texts = [c["summary"] for c in created]
        self.assertEqual(len(texts), 1, texts)
        self.assertIn("寒鸦", texts[0])
        after = len(g.store.recent_events(g.world_id, limit=200))
        self.assertEqual(after, before + 1)

    def test_evolution_rejects_fabricated_player_gift(self):
        from pcg.evolution import _fabricated_player_gift
        self.assertTrue(_fabricated_player_gift("赵残将半枚锈铁驿符交给旅人", "旅人"))
        self.assertTrue(_fabricated_player_gift("蒋冻指递给旅人一碗粥", "旅人"))
        self.assertFalse(_fabricated_player_gift("刘三脚把盐交给了赵残", "旅人"))
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        npc_id = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "赵残",
                                 role="老戍卒", tick=1)
        g.store.update_npc(npc_id, status="旧伤未愈，靠在墙根")
        g.store.commit()

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def chat_tools(self, messages, tools, **kw):
                return {"content": "", "tool_calls": [{
                    "id": "r1", "name": "report_evolution",
                    "arguments": {
                        "summary": "赵残把半枚锈铁驿符交给旅人。",
                        "events": [
                            {"kind": "event", "text": "赵残将半枚锈铁驿符交给旅人"},
                            {"kind": "wildlife", "text": "野狗在断墙根下徘徊"},
                        ],
                        "changes": [
                            {"type": "npc", "name": "赵残",
                             "status": "将半枚锈铁驿符交给旅人",
                             "note": "赵残把驿符交给旅人作信物"},
                        ],
                    }}]}

            def json(self, messages, **kw):
                return {}

        stub = StubLLM()
        orig = g.evolution.llm
        g.evolution.llm = stub
        try:
            made = g.evolution.evolve_scope(
                3, node, 30, g.player.x, g.player.y, elapsed_hours=6)
        finally:
            g.evolution.llm = orig
        summaries = " ".join(m.get("summary", "") for m in made)
        self.assertNotIn("驿符", summaries)
        self.assertNotIn("驿符", str(g.store.get_npc(npc_id).get("status") or ""))
        self.assertTrue(any("虚构了向玩家转交物品" in f for f in g.evolution.failures),
                        g.evolution.failures)


    def test_fact_lines_omit_internal_ids_and_chronicle_strips_them(self):
        from pcg import prompts
        g = self.game
        fact = {"tick": 222, "kind": "sim",
                "data": {"action": "recovered", "actor": "陶哑巴", "actor_id": 15,
                         "cause": "rest"}}
        line = prompts.fact_to_chinese(fact)
        self.assertIn("陶哑巴", line)
        self.assertNotIn("编号", line)
        self.assertNotIn("15", line)
        self.assertNotIn("十五", line)
        collapsed = prompts.fact_to_chinese({
            "tick": 222, "kind": "sim",
            "data": {"action": "collapsed", "actor": "赵残", "actor_id": 18,
                     "cause": "fatigue", "lod": 3}})
        self.assertNotIn("编号", collapsed)
        self.assertNotIn("18", collapsed)
        prompt = prompts.narrate_task(1, "纪元：定和", "1: 第10天06时 某人醒来")
        self.assertIn("不得写进正文", prompt)
        self.assertEqual(
            g.narrator._strip_internal_ids("第十天清晨，陶哑巴结束休息，缓缓醒来，编号十五，神志渐清。"),
            "第十天清晨，陶哑巴结束休息，缓缓醒来，神志渐清。")
        self.assertEqual(
            g.narrator._strip_internal_ids("定和某年第四天，编号十五的废菜窖口坍塌毁坏。"),
            "定和某年第四天，废菜窖口坍塌毁坏。")
        self.assertEqual(
            g.narrator._strip_internal_ids("赵残因疲惫力竭昏倒在地，编号十八，不省人事。"),
            "赵残因疲惫力竭昏倒在地，不省人事。")

    def test_generation_prompts_forbid_phantom_victims_and_duplicate_names(self):
        from pcg import prompts
        task = prompts.chunk_task(1, {"name": "断碑驿残道", "summary": "s", "data": {}},
                                  400, 400, 16,
                                  existing_places=["冷窖坡", "半塌驿墙", "冷佛湾"])
        self.assertIn("同区域已有地块名", task)
        self.assertIn("冷窖坡", task)
        self.assertIn("不得重名", task)
        self.assertIn("不得暗示存在未列入 npcs 的活人正在求救", task)
        tile_prompt = prompts.tile_task(1, {"x": 1, "y": 2, "terrain": "grass"},
                                        "断碑驿残道", "概要", "", "无")
        self.assertIn("不得凭空添加正在求救的被困者", tile_prompt)
        self.assertIn("拍土声", tile_prompt)
        evo = prompts.evolve_task("chunk", 1, "冷窖坡", "", "", "", 6, 2, True)
        self.assertIn("旧危机不得复活", evo)
        self.assertIn("呼救声", evo)
        self.assertIn("处境昏睡", evo)

    def test_sim_sleep_transitions_update_stale_status(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 1, g.player.y + 1
        nid = store.add_npc(wid, x, y, "老更夫", "人类", "测试", hp=10, atk=1, defense=0,
                            state={"sim": {"hunger": 5.0, "fatigue": 94.0, "anger": 0.0,
                                           "morale": 50.0, "meal_tick": 0}})
        store.update_npc(nid, status="正在田埂边巡夜")
        store.commit()
        sim = g.evolution.sim
        sim.step(4, 4, g.player.x, g.player.y)
        npc = store.get_npc(nid)
        self.assertIn("昏", str(npc.get("status") or ""), npc.get("status"))
        self.assertNotIn("巡夜", str(npc.get("status") or ""))
        sim.step(72, 68, g.player.x, g.player.y)
        npc = store.get_npc(nid)
        self.assertNotIn("昏睡不醒", str(npc.get("status") or ""), npc.get("status"))
        self.assertTrue("醒" in str(npc.get("status") or "")
                        or "虚弱" in str(npc.get("status") or ""), npc.get("status"))

    def test_duplicate_chunk_names_are_disambiguated_in_code(self):
        from pcg.world import LOD_ZONE
        g = self.game
        parent_id = g.store.upsert_node(g.world_id, LOD_ZONE, 0, 0, 128, 128,
                                        "zone", "测试区", "s",
                                        {"features": [{"name": "断碑石座"}]}, None, tick=1)
        g.store.upsert_node(g.world_id, LOD_CHUNK, 48, 0, 16, 16,
                            "chunk", "断碑石座", "s", {}, parent_id, tick=1)
        g.store.commit()
        parent = g.store.get_node(g.world_id, LOD_ZONE, 0, 0)

        class FakeLLM:
            def json(self, msgs, **kw):
                return {"name": "断碑石座", "summary": "石碑旁的地块。",
                        "patches": [{"terrain": "grass", "x": 0, "y": 0,
                                     "w": 16, "h": 16}]}

        orig = g.wm.llm
        g.wm.llm = FakeLLM()
        try:
            name, _summary, _norm = g.wm._gen_chunk(parent, 64, 0, 16)
        finally:
            g.wm.llm = orig
        self.assertNotEqual(name, "断碑石座")
        self.assertTrue(name.startswith("断碑石座"), name)
        self.assertLessEqual(len(name), 8)

    def test_sleeping_npc_cannot_act_and_zone_prompt_shows_condition(self):
        from pcg.world import LOD_ZONE
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        px, py = g.player.x, g.player.y
        nid = g.store.add_npc(g.world_id, px + 1, py, "赵残", role="老戍卒", tick=1)
        g.store.update_npc(nid, status="力竭昏倒",
                           state={"sim": {"condition": "sleeping", "hunger": 50,
                                          "fatigue": 95, "anger": 0, "morale": 40}})
        g.store.commit()
        npc = g.store.get_npc(nid)
        g.evolution._apply_change(3, node, 20, {
            "type": "npc", "name": "赵残",
            "status": "断碑残墙附近监视税卡", "note": "体力虚弱但保持警惕"})
        self.assertNotIn("监视", str(g.store.get_npc(nid).get("status") or ""))
        self.assertTrue(any("正在昏睡" in f for f in g.evolution.failures),
                        g.evolution.failures)
        g.evolution._apply_change(3, node, 20, {
            "type": "npc", "name": "赵残", "move": [1, 0]})
        self.assertEqual((g.store.get_npc(nid)["x"], g.store.get_npc(nid)["y"]),
                         (px + 1, py))
        # Zone-level prompt must carry the substrate condition, not just events.
        zone = g.wm.ensure_node(LOD_ZONE, px, py)
        desc = g.evolution._scope_desc(LOD_ZONE, zone)
        self.assertIn("NPC现状", desc)
        self.assertIn("赵残", desc)
        self.assertIn("昏睡", desc)
        # An evolution event that has the sleeper acting is dropped.
        created = g.evolution._apply(3, node, 30, {
            "summary": "风雪暂歇。",
            "events": [{"kind": "event", "text": "赵残在断碑残墙附近监视税卡动向"}],
            "changes": []}, elapsed_hours=1)
        self.assertEqual(created, [])
        self.assertTrue(any("昏睡人物行动" in f for f in g.evolution.failures),
                        g.evolution.failures)

    def test_gift_action_updates_npc_status_memory_and_relation_note(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        nid = g.store.add_npc(g.world_id, px + 1, py, "冷灯芯", role="补鞋匠",
                              state={"sim": {"hunger": 90, "fatigue": 40,
                                             "anger": 0, "morale": 40}}, tick=1)
        g.store.update_npc(nid, status="蜷在旧棚里，饥饿难耐")
        ctx0 = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        apply_program(ctx0, {"effects": [{"op": "grant", "item": "糙麦", "qty": 2}]})
        self.assertEqual(g.player.inventory.get("糙麦"), 2)

        prog, errs = self.tb.action_to_program({
            "content": "你把一把糙麦递给冷灯芯，她接过食物，神色稍缓。",
            "tool_calls": [
                {"id": "g1", "name": "world_misc",
                 "arguments": {"op": "grant", "item": "糙麦", "qty": -1,
                               "reason": "把糙麦递给冷灯芯"}},
                {"id": "g2", "name": "set_npc",
                 "arguments": {"name": "冷灯芯", "hunger": 30, "mood": "安心",
                               "note": "接过旅人递来的糙麦，饥饿得到缓解"}},
                {"id": "g3", "name": "world_misc",
                 "arguments": {"op": "relation", "a_kind": "player",
                               "a_name": "旅人", "b_kind": "npc",
                               "b_name": "冷灯芯", "value": 15,
                               "reason": "赠送糙麦"}},
            ]}, g.player)
        self.assertEqual(errs, {})
        self.assertEqual(prog["effects"][0].get("npc"), "冷灯芯")
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=3)
        lines = apply_program(ctx, prog)
        self.assertEqual(g.player.inventory.get("糙麦"), 1, lines)
        npc = g.store.get_npc(nid)
        self.assertIn("接过旅人递来的糙麦", str(npc.get("status") or ""), npc)
        self.assertNotIn("饥饿难耐", str(npc.get("status") or ""))
        self.assertIn("接过旅人递来的糙麦", str((npc.get("state") or {}).get("last") or ""))
        self.assertLess(float((npc.get("state") or {}).get("sim", {}).get("hunger", 100)), 50)
        mem = g.store.npc_memories(nid, 5)
        self.assertTrue(any("糙麦" in str(m.get("text") or "") for m in mem), mem)
        rows = g.store.relations_for(g.world_id, "npc", "冷灯芯")
        self.assertTrue(any("赠送糙麦" in str(r.get("note") or "") for r in rows), rows)

    def test_evolution_relation_accepts_player_alias_and_merges(self):
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "何婶",
                        role="牧羊妇", tick=1)
        g.store.commit()
        g.evolution._apply(3, node, 12, {
            "summary": "旅人与何婶做了交易。", "events": [],
            "changes": [{"type": "relation", "a_kind": "npc", "a_name": "旅人",
                         "b_kind": "npc", "b_name": "何婶", "kind": "贸易",
                         "value": 4, "note": "公平交易"}]}, elapsed_hours=1)
        rows = g.store.relations_for(g.world_id, "npc", "何婶")
        self.assertEqual(len(rows), 1, rows)
        self.assertEqual((rows[0]["a_name"], rows[0]["b_kind"], rows[0]["b_name"]),
                         ("何婶", "player", g.player.data["name"]))
        self.assertFalse(any("并不存在" in f for f in g.evolution.failures),
                         g.evolution.failures)
        # explicit player kind from the other direction merges instead of duplicating
        g.evolution._apply(3, node, 13, {
            "summary": "又做了一笔交易。", "events": [],
            "changes": [{"type": "relation", "a_kind": "player", "a_name": "旅人",
                         "b_kind": "npc", "b_name": "何婶", "kind": "贸易",
                         "value": 5, "note": "再交易"}]}, elapsed_hours=1)
        rows = g.store.relations_for(g.world_id, "npc", "何婶")
        self.assertEqual(len(rows), 1, rows)
        self.assertEqual(rows[0]["value"], 5)

    def test_dialogue_claims_player_handover_is_rejected(self):
        from pcg.genres import claims_player_handover
        tb = self.tb
        self.assertTrue(claims_player_handover("焦拐子从布袋里摸出一小把干草茎递过来。"))
        self.assertTrue(claims_player_handover("他笑着把干草茎递给你。"))
        self.assertTrue(claims_player_handover("焦拐子给旅人一小把灰绿色干草茎，说可掩人耳目。"))
        self.assertTrue(claims_player_handover("赵残将半枚锈铁驿符交给旅人"))
        self.assertFalse(claims_player_handover("我给你指条路，往北走。"))
        self.assertFalse(claims_player_handover("刘三脚把盐交给了赵残。"))
        self.assertFalse(claims_player_handover("我会教你辨认那种草，明早你自己去采。"))

        bad = {"content": "焦拐子蹲在营地边，从褪色布袋里摸出一小把干草茎递过来。\n"
                          "「拿着，磨碎了掺在盐包里。」",
               "tool_calls": [
                   {"id": "r1", "name": "npc_reaction",
                    "arguments": {"mood": "喜悦", "action": "none"}},
                   {"id": "m1", "name": "remember",
                    "arguments": {"kind": "fact", "about": "焦拐子",
                                  "text": "焦拐子给旅人一小把灰绿色干草茎，说可掩人耳目。"}},
                   {"id": "u1", "name": "update_relation",
                    "arguments": {"kind": "相识", "value": 2,
                                  "note": "主动递给旅人一把干草茎"}},
               ]}
        data, errs = tb.dialogue_to_data(bad)
        self.assertIn("m1", errs)
        self.assertIn("无法实际转移", errs["m1"])
        self.assertIn("u1", errs)
        self.assertIn("r1", errs)
        self.assertIn("无法真正转移", errs["r1"])
        self.assertEqual(data["memories"], [])
        self.assertEqual(data["relation_changes"], [])
        self.assertTrue(any(a["status"] == "rejected"
                            for a in tb.audit_snapshot(10)))

        good = {"content": "我会教你辨认那种草，明早你自己去坡脚采。",
                "tool_calls": [
                    {"id": "r2", "name": "npc_reaction",
                     "arguments": {"mood": "平静", "action": "none"}},
                    {"id": "m2", "name": "remember",
                     "arguments": {"kind": "promise", "about": "旅人",
                                   "text": "焦拐子答应明早指点旅人辨认掩盐的干草。"}},
                    {"id": "u2", "name": "update_relation",
                     "arguments": {"kind": "相识", "value": 1,
                                   "note": "答应带路去采草药"}},
                ]}
        data, errs = tb.dialogue_to_data(good)
        self.assertEqual(errs, {})
        self.assertEqual(len(data["memories"]), 1)
        self.assertEqual(len(data["relation_changes"]), 1)

    def test_update_object_effect_and_tool_preserve_single_origin(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        oid = g.store.add_object(
            g.world_id, px + 1, py, "object", "卧牛石",
            "半人高的浑圆巨石横卧河床", solid=0, tick=1)
        far_oid = g.store.add_object(
            g.world_id, px + 6, py, "object", "远处石碑", "一块旧石碑",
            solid=0, tick=1)
        g.store.commit()
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)

        lines = apply_program(ctx, {"effects": [
            {"op": "update_object", "id": oid, "desc": "拨开碎渣，露出箭头刻痕"}]})
        self.assertTrue(any("现在的样子变了" in line for line in lines), lines)
        obj = g.store.get_object(oid)
        self.assertEqual(obj["desc"],
                         "拨开碎渣，露出箭头刻痕（原为：半人高的浑圆巨石横卧河床）")
        self.assertEqual(obj["updated_tick"], 2)
        lines = apply_program(ctx, {"effects": [
            {"op": "update_object", "id": oid, "desc": "刻痕被雪水冲得清晰可见"}]})
        obj = g.store.get_object(oid)
        self.assertEqual(obj["desc"],
                         "刻痕被雪水冲得清晰可见（原为：半人高的浑圆巨石横卧河床）")
        self.assertEqual(obj["desc"].count("原为"), 1)

        # Too far away: refused with a visible reason and no state change.
        lines = apply_program(ctx, {"effects": [
            {"op": "update_object", "id": far_oid, "desc": "被擦亮了"}]})
        self.assertTrue(any("太远" in line for line in lines), lines)
        self.assertEqual(g.store.get_object(far_oid)["desc"], "一块旧石碑")

        # The native tool call converts into the same effect op.
        prog, errs = self.tb.action_to_program(
            {"content": "你蹲下拨开石面上的碎渣。", "tool_calls": [{
                "id": "u1", "name": "update_object",
                "arguments": {"id": oid, "desc": "碎渣被拨开，刻痕露出"}}]},
            g.player)
        self.assertEqual(errs, {})
        self.assertEqual(prog["effects"][0]["op"], "update_object")

    def test_create_object_honors_explicit_solid_flag_for_structural_kinds(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (x, y)
                break
        self.assertIsNotNone(target)
        tx, ty = target
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [{
            "op": "create_object", "x": tx, "y": ty, "kind": "ruin",
            "name": "旧盐径入口", "desc": "两块歪倒石碑之间的可通行窄路",
            "solid": False}]})
        self.assertTrue(any("旧盐径入口" in line for line in lines), lines)
        entry = next(o for o in g.store.objects_at(g.world_id, tx, ty)
                     if o["name"] == "旧盐径入口")
        self.assertEqual(entry["solid"], 0, "explicit solid=false must win over kind default")

        lines = apply_program(ctx, {"effects": [{
            "op": "create_object", "x": tx, "y": ty, "kind": "ruin",
            "name": "残破石墙", "desc": "一堵塌了半边的石墙"}]})
        wall = next(o for o in g.store.objects_at(g.world_id, tx, ty)
                    if o["name"] == "残破石墙")
        self.assertEqual(wall["solid"], 1, "omitted solid still follows the kind table")

        lines = apply_program(ctx, {"effects": [{
            "op": "update_object", "id": wall["id"], "desc": "石墙被撬开一道缺口",
            "solid": False}]})
        self.assertTrue(any("现在的样子变了" in line for line in lines), lines)
        wall = g.store.get_object(wall["id"])
        self.assertEqual(wall["solid"], 0)

        # The player can now walk through, and the wall cannot be made solid
        # again while the player stands on its tile.
        lines = apply_program(ctx, {"effects": [{"op": "move_player", "x": tx, "y": ty}]})
        self.assertFalse(any("无法移动" in line for line in lines), lines)
        self.assertEqual((g.player.x, g.player.y), (tx, ty))
        lines = apply_program(ctx, {"effects": [{
            "op": "update_object", "id": wall["id"], "solid": True}]})
        self.assertTrue(any("无法把" in line for line in lines), lines)
        self.assertEqual(g.store.get_object(wall["id"])["solid"], 0)

        prog, errs = self.tb.action_to_program(
            {"content": "你把入口清理出来。", "tool_calls": [{
                "id": "u1", "name": "update_object",
                "arguments": {"id": entry["id"], "desc": "入口已清开",
                              "solid": False}}]}, g.player)
        self.assertEqual(errs, {})
        self.assertIs(prog["effects"][0]["solid"], False)

    def test_world_misc_memory_without_npc_is_rejected_before_apply(self):
        g = self.game
        resp = {"content": "你在石面上辨认出刻痕。", "tool_calls": [{
            "id": "m1", "name": "world_misc",
            "arguments": {"op": "memory", "about": "卧牛石",
                          "text": "卧牛石上有指北刻痕和“绕西壑，避卡”字样"}}]}
        prog, errs = self.tb.action_to_program(resp, g.player)
        self.assertIn("m1", errs)
        self.assertIn("npc", errs["m1"])
        self.assertEqual([e for e in prog.get("effects", []) if e.get("op") == "memory"], [])

        ok = {"content": "你在石面上辨认出刻痕。", "tool_calls": [{
            "id": "m2", "name": "world_misc",
            "arguments": {"op": "memory", "npc": "邵矮墩", "about": "卧牛石",
                          "text": "卧牛石上有指北刻痕"}}]}
        prog2, errs2 = self.tb.action_to_program(ok, g.player)
        self.assertEqual(errs2, {})
        self.assertEqual(prog2["effects"][0]["op"], "memory")
        self.assertEqual(prog2["effects"][0]["npc"], "邵矮墩")

    def test_chunk_connect_passable_carves_entrance_to_sealed_pocket(self):
        from collections import deque
        from pcg.terrain import CODE_TO_TERRAIN, is_solid
        rows = [
            "#####",
            "#+++#",
            "#####",
            "#...#",
            "#...#",
        ]
        fixed = self.game.wm._connect_passable(rows, 5)
        passable = lambda ch: not is_solid(CODE_TO_TERRAIN.get(ch, "grass"))
        cells = {(x, y) for y in range(5) for x in range(5)
                 if passable(fixed[y][x])}
        self.assertIn((1, 1), cells)
        self.assertIn((1, 3), cells)
        start = (1, 1)
        seen = {start}
        dq = deque([start])
        while dq:
            x, y = dq.popleft()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in cells and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    dq.append((nx, ny))
        self.assertEqual(seen, cells)
        self.assertNotEqual(rows, fixed)

    def test_new_chunk_links_passable_region_across_chunk_border(self):
        from pcg.world import LOD_CHUNK
        g = self.game
        wid = g.world_id
        # Neighbour already has a passable tile just west of the new chunk.
        g.store.upsert_tile(wid, 299, 300, "grass", biome="grass", tick=1)
        rows = ["#" * 16 for _ in range(16)]
        rows[0] = "#." + "#" * 14  # grass at (301,300), border (300,300) is mountain
        data = {"rows": rows, "features": [], "npcs": [], "relations": []}
        g.store.upsert_node(wid, LOD_CHUNK, 300, 300, 16, 16, "chunk", "边角地",
                            "", data, None, tick=1)
        node = g.store.get_node(wid, LOD_CHUNK, 300, 300)
        g.store.commit()
        g.wm._materialize_chunk(node)
        g.store.commit()
        border = g.store.get_tile(wid, 300, 300)
        self.assertFalse(is_solid(border["terrain"]))
        self.assertEqual(border["terrain"], "grass")

    def test_repair_passable_connectivity_joins_sealed_pocket(self):
        from collections import deque
        g = self.game
        wid = g.world_id
        px, py = g.player.x, g.player.y
        # Pick a 3x3 ring far from the player inside the starting chunk.
        corners = [(66, 66), (77, 66), (66, 77), (77, 77)]
        cx, cy = max(corners, key=lambda c: abs(c[0] - px) + abs(c[1] - py))
        for yy in range(cy - 1, cy + 2):
            for xx in range(cx - 1, cx + 2):
                terrain = "grass" if (xx, yy) == (cx, cy) else "mountain"
                g.store.upsert_tile(wid, xx, yy, terrain, biome=terrain, tick=1)
        g.store.commit()
        # Sanity: center is sealed before the repair.
        def flood():
            seen = {(px, py)}
            dq = deque([(px, py)])
            while dq:
                x, y = dq.popleft()
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if (nx, ny) in seen:
                        continue
                    t = g.store.get_tile(wid, nx, ny)
                    if t and not is_solid(t["terrain"]):
                        seen.add((nx, ny))
                        dq.append((nx, ny))
            return seen
        self.assertNotIn((cx, cy), flood())
        carved = g.wm.repair_passable_connectivity((px, py))
        self.assertGreaterEqual(carved, 1)
        self.assertIn((cx, cy), flood())

    def test_object_evolution_keeps_single_origin_and_skips_destroyed(self):
        g = self.game
        ch = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        oid = g.store.add_object(g.world_id, g.player.x + 1, g.player.y,
                                 "object", "石磨", "一盘旧石磨", solid=0, tick=1)
        g.store.commit()
        g.evolution._apply_change(LOD_CHUNK, ch, 100, {
            "type": "object", "id": oid, "desc": "磨盘裂开"})
        g.evolution._apply_change(LOD_CHUNK, ch, 101, {
            "type": "object", "id": oid, "desc": "磨盘又碎了一块"})
        obj = g.store.get_object(oid)
        self.assertEqual(obj["desc"], "磨盘又碎了一块（原为：一盘旧石磨）")
        self.assertEqual(obj["desc"].count("原为"), 1)

        g.evolution._apply_change(LOD_CHUNK, ch, 102, {
            "type": "object", "id": oid, "destroyed": True, "desc": "只剩碎磨盘"})
        g.evolution._apply_change(LOD_CHUNK, ch, 103, {
            "type": "object", "id": oid, "desc": "碎磨盘再次变化"})
        dead = g.store.get_object(oid)
        self.assertEqual(dead["alive"], 0)
        self.assertEqual(dead["desc"], "只剩碎磨盘")
        self.assertTrue(any("已成残迹" in f for f in g.evolution.failures),
                        g.evolution.failures)

    def test_narrator_talk_strips_handover_claims_after_retry(self):
        g = self.game
        nid = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "焦拐子",
                              race="人族", role="采药人", tick=0)
        g.store.commit()
        npc = g.store.get_npc(nid)
        bad_resp = {
            "content": "焦拐子摸出一小把灰绿色干草茎递过来。「拿着，磨碎了掺在盐里。」",
            "tool_calls": [
                {"id": "r1", "name": "npc_reaction",
                 "arguments": {"mood": "喜悦", "action": "none"}},
                {"id": "m1", "name": "remember",
                 "arguments": {"kind": "fact", "about": "焦拐子",
                               "text": "焦拐子给旅人一小把灰绿色干草茎，可掩人耳目。"}},
                {"id": "u1", "name": "update_relation",
                 "arguments": {"kind": "相识", "value": 2,
                               "note": "主动递给旅人干草茎"}},
            ]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return bad_resp

            def json(self, msgs, **kw):
                return {"reply": "他把干草茎递给你。", "mood": "平静", "action": "none",
                        "memories": [{"kind": "fact", "about": "焦拐子",
                                      "text": "焦拐子给旅人一小把干草茎。"}],
                        "relation_changes": [{"kind": "相识", "value": 2,
                                              "note": "递给旅人干草茎"}]}

        stub = StubLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            res = g.narrator.talk(g.player, npc, "能给我点掩盐的草药吗？")
            self.assertEqual(len(stub.calls), 2)
            self.assertNotIn("递过来", res["reply"])
            self.assertNotIn("拿着", res["reply"])
            mems = g.store.npc_memories(npc["id"])
            self.assertFalse(any("干草茎" in m["text"] or "给旅人" in m["text"]
                                 for m in mems), mems)
            self.assertTrue(any("对方曾问我" in m["text"] for m in mems), mems)
            rels = g.store.relations_for(g.world_id, "npc", "焦拐子")
            self.assertFalse(any("递给旅人" in (r.get("note") or "") for r in rels), rels)

            # legacy JSON path applies the same storage-boundary guard
            stub.native_tools = False
            res2 = g.narrator.talk(g.player, npc, "那草药呢？")
            self.assertEqual(res2["reply"], "……")
            mems2 = g.store.npc_memories(npc["id"])
            self.assertFalse(any("干草茎" in m["text"] for m in mems2), mems2)
        finally:
            g.narrator.llm = orig

    def test_narrator_talk_retries_empty_prose_reply(self):
        g = self.game
        nid = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "冷裹足",
                              race="人族", role="私盐脚夫", tick=0)
        g.store.commit()
        npc = g.store.get_npc(nid)
        responses = [
            {"content": "", "tool_calls": [
                {"id": "r1", "name": "npc_reaction",
                 "arguments": {"action": "info", "mood": "平静"}}]},
            {"content": "背风道能走，得从断碑往西踩着干沟绕；旧矿坑入口塌了半边，我没进去过。",
             "tool_calls": [
                {"id": "r2", "name": "npc_reaction",
                 "arguments": {"action": "info", "mood": "平静"}}]},
        ]

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return responses[min(len(self.calls) - 1, len(responses) - 1)]

            def json(self, msgs, **kw):
                raise AssertionError("empty prose retry must stay on tool path")

        stub = StubLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            res = g.narrator.talk(g.player, npc, "背风道怎么走？")
            self.assertEqual(len(stub.calls), 2)
            self.assertIn("背风道能走", res["reply"])
            self.assertTrue(any("回复正文" in str(m.get("content") or "")
                                for m in stub.calls[1]), stub.calls[1])
        finally:
            g.narrator.llm = orig

    def test_narrator_talk_retries_third_person_summary_reply(self):
        g = self.game
        nid = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "冷裹足",
                              race="人族", role="私盐脚夫", tick=0)
        g.store.commit()
        npc = g.store.get_npc(nid)
        responses = [
            {"content": "老漆林他倒是认得。干粮不多了，但他可以告诉旅人哪里可能有东西吃，"
                        "算是给了个方向。",
             "tool_calls": [
                {"id": "r1", "name": "npc_reaction",
                 "arguments": {"action": "info", "mood": "平静"}}]},
            {"content": "“往西北走，过了断碑踩着碎石干沟进，沟口有棵歪脖子榆树，"
                        "树根底下埋着前年剩的干粮。”",
             "tool_calls": [
                {"id": "r2", "name": "npc_reaction",
                 "arguments": {"action": "info", "mood": "平静"}}]},
        ]

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return responses[min(len(self.calls) - 1, len(responses) - 1)]

            def json(self, msgs, **kw):
                raise AssertionError("summary retry must stay on tool path")

        stub = StubLLM()
        orig = g.narrator.llm
        g.narrator.llm = stub
        try:
            res = g.narrator.talk(g.player, npc, "断碑往西的干沟怎么走？有吃的吗？")
            self.assertEqual(len(stub.calls), 2)
            self.assertIn("往西北走", res["reply"])
            self.assertTrue(any("第三人称摘要" in str(m.get("content") or "")
                                for m in stub.calls[1]), stub.calls[1])
        finally:
            g.narrator.llm = orig

    def test_action_error_retry_keeps_valid_effects_when_model_drops_them(self):
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (x, y)
                break
        self.assertIsNotNone(target)
        wall_id = g.store.add_object(g.world_id, target[0], target[1], "ruin", "石墙",
                                     "堵路的石墙", solid=1, tick=1)
        g.store.commit()
        first = {"content": "你撬开了石墙上的缺口。", "tool_calls": [
            {"id": "u1", "name": "update_object",
             "arguments": {"id": wall_id, "desc": "石墙缺口已清开", "solid": False}},
            {"id": "m1", "name": "world_misc",
             "arguments": {"op": "memory", "about": "石墙", "text": "清开了石墙"}},
        ]}
        second = {"content": "你撬开了石墙上的缺口。", "tool_calls": [
            {"id": "e1", "name": "world_misc",
             "arguments": {"op": "event", "text": "你清开了石墙缺口。"}}]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return first if len(self.calls) == 1 else second

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        try:
            prog = g.actions.resolve(g.player, "清开石墙缺口")
        finally:
            g.actions.llm = orig
        self.assertEqual(len(stub.calls), 2)
        ops = [e.get("op") for e in prog.get("effects", [])]
        self.assertIn("update_object", ops)
        self.assertNotIn("memory", ops)
        g.actions.apply(g.player, prog)
        wall = g.store.get_object(wall_id)
        self.assertEqual(wall["solid"], 0)
        self.assertIn("石墙缺口已清开", wall["desc"])
        retry_prompt = json.dumps(stub.calls[1], ensure_ascii=False)
        self.assertIn("重新给出完整的一轮工具调用", retry_prompt)

    def test_action_retry_keeps_npc_gift_updates_when_model_only_repeats_grant(self):
        """Live torch gift: an English prose word forced a retry; the retry kept
        only the grant and silently dropped set_npc/relation.  Merge must
        preserve accepted round-one effects and the inferred recipient."""
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        nid = g.store.add_npc(g.world_id, px + 1, py, "贺断指", role="坡地拾荒人",
                              state={"sim": {"hunger": 60, "fatigue": 70,
                                             "anger": 0, "morale": 40}}, tick=1)
        g.store.update_npc(nid, status="蜷缩在断碑背风处，几乎失去知觉")
        g.store.commit()
        ctx0 = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        apply_program(ctx0, {"effects": [{"op": "grant", "item": "简易火把", "qty": 1}]})
        self.assertEqual(g.player.inventory.get("简易火把"), 1)

        first = {"content": "你把火把递到贺断指眼前，橙红 Flame 映亮他满是冻疮的脸。",
                 "tool_calls": [
                     {"id": "g1", "name": "world_misc",
                      "arguments": {"op": "grant", "item": "简易火把", "qty": -1,
                                    "note": "将火把递给贺断指取暖"}},
                     {"id": "s1", "name": "set_npc",
                      "arguments": {"name": "贺断指", "mood": "安心", "hp": 10,
                                    "note": "接过火把取暖，冻僵的手指逐渐恢复知觉",
                                    "relation_value": 8, "relation_kind": "施恩"}},
                 ]}
        second = {"content": "你把火把递到贺断指眼前，跳动的火苗映亮他满是冻疮的脸。",
                  "tool_calls": [
                      {"id": "g2", "name": "world_misc",
                       "arguments": {"op": "grant", "item": "简易火把", "qty": -1,
                                     "note": "将火把递给贺断指取暖"}},
                  ]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return first if len(self.calls) == 1 else second

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        try:
            prog = g.actions.resolve(g.player, "把火把递给贺断指")
        finally:
            g.actions.llm = orig
        self.assertEqual(len(stub.calls), 2)
        effects = [e for e in prog.get("effects", []) if isinstance(e, dict)]
        grants = [e for e in effects if e.get("op") == "grant"]
        self.assertEqual(len(grants), 1, effects)
        self.assertEqual(grants[0].get("npc"), "贺断指", grants[0])
        self.assertTrue(any(e.get("op") == "set_npc" for e in effects), effects)
        self.assertNotIn("Flame", str(prog.get("narrative") or ""))
        g.actions.apply(g.player, prog)
        self.assertNotIn("简易火把", g.player.inventory)
        npc = g.store.get_npc(nid)
        self.assertIn("接过火把取暖", str(npc.get("status") or ""), npc)
        mem = g.store.npc_memories(nid, 5)
        self.assertTrue(any("简易火把" in str(m.get("text") or "") for m in mem), mem)
        rows = g.store.relations_for(g.world_id, "npc", "贺断指")
        self.assertTrue(any("接过火把取暖" in str(r.get("note") or "") for r in rows), rows)

    def test_failed_action_effect_gets_one_feedback_retry(self):
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (x, y)
                break
        self.assertIsNotNone(target)
        tx, ty = target
        wall_id = g.store.add_object(g.world_id, tx, ty, "ruin", "残破石墙",
                                     "堵住入口的半截石墙", solid=1, tick=1)
        g.store.commit()
        first = {"content": "你试图走进石墙。", "tool_calls": [{
            "id": "t1", "name": "move_player", "arguments": {"x": tx, "y": ty}}]}
        second = {"content": "你把石墙的缺口清开。", "tool_calls": [{
            "id": "t2", "name": "update_object",
            "arguments": {"id": wall_id, "desc": "石墙被撬开可通行的缺口",
                          "solid": False}}]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return first if len(self.calls) == 1 else second

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                g._do_freeform("我把堵路石墙的缺口清开", allow_replay=False)
        finally:
            g.actions.llm = orig
        out = buf.getvalue()
        self.assertEqual(len(stub.calls), 2)
        self.assertIn("动作受阻", out)
        self.assertNotIn("你试图走进石墙", out)
        self.assertNotIn("无法移动", out)
        self.assertIn("现在的样子变了", out)
        self.assertEqual((g.player.x, g.player.y), (px, py))
        wall = g.store.get_object(wall_id)
        self.assertEqual(wall["solid"], 0)
        self.assertIn("石墙被撬开可通行的缺口", wall["desc"])
        # The retry prompt carries the real execution error.
        last_prompt = json.dumps(stub.calls[1], ensure_ascii=False)
        self.assertIn("上一次动作执行失败", last_prompt)
        self.assertIn("挡住了去路", last_prompt)

    def test_auto_fallback_narrative_does_not_claim_blocked_move_in_partial_failure(self):
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (dx, dy)
                break
        self.assertIsNotNone(target)
        dx, dy = target
        g.store.add_npc(g.world_id, px + dx, py + dy, "挡路人",
                        role="过路山民", tick=3)
        g.store.commit()
        response = {"content": "", "tool_calls": [
            {"id": "m1", "name": "move_player", "arguments": {"dx": dx, "dy": dy}},
            {"id": "g1", "name": "world_misc",
             "arguments": {"op": "grant", "item": "细柴", "qty": 1}},
        ]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return response

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                g._do_freeform("我往挡路人那边挪一步，顺手拾起一根细柴",
                               allow_replay=False)
        finally:
            g.actions.llm = orig
        out = buf.getvalue()
        self.assertEqual(len(stub.calls), 1)
        self.assertNotIn("挪了一步", out)
        self.assertIn("没能如愿", out)
        self.assertIn("无法移动", out)
        self.assertEqual((g.player.x, g.player.y), (px, py))
        self.assertEqual(g.player.inventory.get("细柴"), 1)

    def test_single_set_tile_success_is_not_treated_as_blocked_retry(self):
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (dx, dy)
                break
        self.assertIsNotNone(target)
        dx, dy = target
        response = {"content": "", "tool_calls": [
            {"id": "s1", "name": "set_tile",
             "arguments": {"dx": dx, "dy": dy, "terrain": "grass",
                           "name": "踩实的地皮", "desc": "被脚踩实的短草地"}},
        ]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return response

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                g._do_freeform("我把脚边的地皮踩实", allow_replay=False)
        finally:
            g.actions.llm = orig
        out = buf.getvalue()
        self.assertEqual(len(stub.calls), 1)
        self.assertNotIn("动作受阻", out)
        self.assertIn("改变了脚下地形", out)
        tile = g.store.get_tile(g.world_id, px + dx, py + dy)
        self.assertEqual(tile["terrain"], "grass")

    def test_disconnected_cleared_tile_gets_reality_warning(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        # Wall off a tile within reach so it cannot be reached from the player.
        for x, y in ((px + 1, py), (px + 2, py), (px + 3, py),
                     (px + 2, py - 1), (px + 2, py + 1)):
            g.store.update_tile_fields(g.world_id, x, y, terrain="mountain", desc=None)
        g.store.commit()
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=5)
        lines = apply_program(ctx, {"effects": [
            {"op": "set_tile", "dx": 2, "dy": 0, "terrain": "road",
             "name": "孤路", "desc": "石缝里的窄道"}]})
        self.assertTrue(any("变为road" in line for line in lines), lines)
        self.assertTrue(any("仍被岩壁隔断" in line for line in lines), lines)

        # Clearing the intervening tile in the same action forms a continuous
        # chain from the player's tile, so no warning is emitted.
        g.store.update_tile_fields(g.world_id, px + 2, py, terrain="mountain", desc=None)
        g.store.commit()
        lines2 = apply_program(ctx, {"effects": [
            {"op": "set_tile", "dx": 1, "dy": 0, "terrain": "road", "desc": "先清开近处"},
            {"op": "set_tile", "dx": 2, "dy": 0, "terrain": "road", "desc": "再清开远处"}]})
        self.assertTrue(any("变为road" in line for line in lines2), lines2)
        self.assertFalse(any("仍被岩壁隔断" in line for line in lines2), lines2)

    def test_set_tile_only_action_is_recorded_in_world_history(self):
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (dx, dy)
                break
        self.assertIsNotNone(target)
        dx, dy = target
        response = {"content": "", "tool_calls": [
            {"id": "s1", "name": "set_tile",
             "arguments": {"dx": dx, "dy": dy, "terrain": "grass",
                           "name": "踩实的地皮", "desc": "被脚踩实的短草地"}},
        ]}

        class StubLLM:
            native_tools = True
            backend_name = "http"
            mock = False

            def __init__(self):
                self.calls = []

            def chat_tools(self, msgs, tools, **kw):
                self.calls.append(list(msgs))
                return response

        stub = StubLLM()
        orig = g.actions.llm
        g.actions.llm = stub
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                g._do_freeform("我把脚边的地皮踩实", allow_replay=False)
        finally:
            g.actions.llm = orig
        self.assertEqual(len(stub.calls), 1)
        evs = g.store.recent_events(g.world_id, limit=20)
        self.assertTrue(any(e.get("kind") == "action"
                            and "改变了脚下地形" in (e.get("summary") or "")
                            for e in evs), evs[:5])

    def test_set_tile_solid_with_passage_wording_is_rejected_before_apply(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (x, y)
                break
        self.assertIsNotNone(target)
        tx, ty = target
        bad = {"content": "你发现了一条可猫腰穿过的坑道缝隙。", "tool_calls": [
            {"id": "t1", "name": "set_tile",
             "arguments": {"x": tx, "y": ty, "terrain": "cave", "name": "旧坑道豁口",
                           "desc": "两块巨岩间狭窄的缝隙，可容一人猫腰通过"}},
            {"id": "o1", "name": "create_object",
             "arguments": {"x": tx, "y": ty, "kind": "rock", "name": "图索石",
                           "desc": "半埋在碎石里的标记石", "solid": False}},
        ]}
        prog, errors = self.tb.action_to_program(bad, g.player)
        self.assertIn("t1", errors)
        self.assertIn("会挡住去路", errors["t1"])
        self.assertEqual([e["op"] for e in prog["effects"]], ["create_object"])
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        apply_program(ctx, prog)
        tile = g.store.get_tile(g.world_id, tx, ty)
        self.assertFalse(is_solid(tile["terrain"]),
                         "a rejected cave edit must not seal the passage")

        fixed = {"content": "你清开了旧坑道豁口，窄缝能容一人猫腰通过。", "tool_calls": [
            {"id": "t2", "name": "set_tile",
             "arguments": {"x": tx, "y": ty, "terrain": "road", "name": "旧坑道豁口",
                           "desc": "两块巨岩间狭窄的土路，可容一人猫腰通过"}},
        ]}
        prog2, errors2 = self.tb.action_to_program(fixed, g.player)
        self.assertEqual(errors2, {})
        apply_program(ctx, prog2)
        tile = g.store.get_tile(g.world_id, tx, ty)
        self.assertEqual(tile["terrain"], "road")
        self.assertFalse(is_solid(tile["terrain"]))

        # A real vertical shaft on the player's tile is still allowed.
        shaft = {"content": "你向下挖出一口竖井。", "tool_calls": [
            {"id": "s1", "name": "set_tile",
             "arguments": {"dx": 0, "dy": 0, "terrain": "cave", "name": "井口",
                           "desc": "垂直向下的黑黢黢竖井"}},
        ]}
        _prog3, errors3 = self.tb.action_to_program(shaft, g.player)
        self.assertEqual(errors3, {})

    def test_action_planning_leak_narrative_is_replaced_with_fallback(self):
        g = self.game
        raw = ("玩家想走到卧牛石旁擦看石面，但卧牛石本身是实心岩石，挡在(-92,-3)无法直接踏入。"
               "让我重新审视：玩家在(-90,-2)，相对偏移是dx=-2, dy=-1。"
               "修正方案：先移动到卧牛石相邻格，再执行擦拭动作。")
        resp = {"content": raw, "tool_calls": [
            {"id": "m1", "name": "move_player", "arguments": {"dx": -1, "dy": -1}},
        ]}
        prog, errs = self.tb.action_to_program(resp, g.player)
        self.assertEqual(errs, {})
        self.assertNotIn("玩家", prog["narrative"])
        self.assertNotIn("修正方案", prog["narrative"])
        self.assertNotIn("(-92,-3)", prog["narrative"])
        self.assertTrue(prog["narrative"].startswith("你"))
        self.assertEqual(prog["effects"][0]["op"], "move_player")
        # Normal second-person prose containing none of the planning markers
        # is still preserved verbatim.
        good = {"content": "你俯身擦去石上的霜痕，看清了前人刻下的浅记。", "tool_calls": [
            {"id": "u1", "name": "update_object",
             "arguments": {"id": 999999, "desc": "石面霜痕被擦净，露出模糊刻记"}},
        ]}
        prog2, errs2 = self.tb.action_to_program(good, g.player)
        self.assertEqual(errs2, {})
        self.assertTrue(prog2["narrative"].startswith("你俯身擦去石上的霜痕"))
        # The legacy JSON fallback path must not leak planning text either.
        legacy = g.actions._normalize_action(
            {"feasible": True, "narrative": raw,
             "effects": [{"op": "move_player", "dx": 1, "dy": 0}]})
        self.assertNotIn("玩家", legacy["narrative"])
        self.assertNotIn("修正方案", legacy["narrative"])

    def test_update_object_clearing_on_solid_tile_requires_matching_set_tile(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        tx, ty = px + 2, py
        g.store.update_tile_fields(g.world_id, tx, ty, terrain="mountain")
        g.store.update_tile_fields(g.world_id, tx, ty, name="风蚀隘口")
        oid = g.store.add_object(g.world_id, tx, ty, "ruin", "风倒木栏",
                                 "几根折断的旧木桩倒在草坡上", solid=0, tick=1)
        g.store.commit()
        bad = {"content": "你撬开风倒木栏残骸，清出通往高草的窄道。", "tool_calls": [
            {"id": "u1", "name": "update_object",
             "arguments": {"id": oid, "solid": False,
                           "desc": "被撬散的风倒木栏残骸，中间露出窄道"}},
            {"id": "t1", "name": "set_tile",
             "arguments": {"x": px, "y": py, "terrain": "grass",
                           "desc": "清理出的窄道"}},
        ]}
        prog, errors = self.tb.action_to_program(bad, g.player)
        self.assertIn("u1", errors)
        self.assertIn("set_tile", errors["u1"])
        self.assertIn(f"({tx},{ty})", errors["u1"])
        self.assertNotIn("update_object", [e.get("op") for e in prog["effects"]])

        good = {"content": "你撬开风倒木栏残骸，清出通往高草的窄道。", "tool_calls": [
            {"id": "u2", "name": "update_object",
             "arguments": {"id": oid, "solid": False,
                           "desc": "被撬散的风倒木栏残骸，中间露出窄道"}},
            {"id": "t2", "name": "set_tile",
             "arguments": {"x": tx, "y": ty, "terrain": "road", "name": "窄道",
                           "desc": "推开木栏后清出的窄土路，可容一人通过"}},
        ]}
        prog2, errors2 = self.tb.action_to_program(good, g.player)
        self.assertEqual(errors2, {})
        self.assertEqual([e.get("op") for e in prog2["effects"]],
                         ["update_object", "set_tile"])
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        apply_program(ctx, prog2)
        tile = g.store.get_tile(g.world_id, tx, ty)
        self.assertEqual(tile["terrain"], "road")
        self.assertFalse(is_solid(tile["terrain"]))

    def test_action_scene_lists_nearest_blocker_direction(self):
        g = self.game
        px, py = g.player.x, g.player.y
        g.store.update_tile_fields(g.world_id, px + 1, py, terrain="grass")
        g.store.update_tile_fields(g.world_id, px + 2, py, terrain="cave")
        g.store.update_tile_fields(g.world_id, px + 2, py, name="试岩")
        g.store.commit()
        scene = g.actions.scene(g.player)
        self.assertIn("阻挡方向：", scene)
        self.assertIn(f"正东2格({px + 2},{py})试岩（cave，阻挡通行）", scene)

    def test_update_object_keeps_long_original_tail(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if (t and not is_solid(t["terrain"])
                    and not g.store.objects_at(g.world_id, x, y)
                    and not g.store.npcs_at(g.world_id, x, y)):
                target = (x, y)
                break
        self.assertIsNotNone(target)
        tx, ty = target
        old = ("半埋在土里的旧界石，正面凿着「绕西壑避卡」，背面小字写着"
               "「前行至背风道深处」，字迹被多年风沙磨得发浅但尚能辨认。")
        oid = g.store.add_object(g.world_id, tx, ty, "ruin", "旧界石", old,
                                 solid=1, tick=1)
        g.store.commit()
        new = ("界石上的浮土被擦净，字迹清楚可辨，确实写着前人留下的走私暗记："
               "绕西壑避卡，前行至背风道深处，字口里还嵌着盐霜。")
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [
            {"op": "update_object", "id": oid, "desc": new}]})
        self.assertTrue(any("现在的样子变了" in line for line in lines), lines)
        obj = g.store.get_object(oid)
        self.assertIn(new, obj["desc"])
        self.assertIn("背风道深处」，字迹被多年风沙磨得发浅但尚能辨认。）", obj["desc"])
        self.assertEqual(obj["desc"].count("（原为："), 1)

    def test_action_scene_marks_named_adjacent_blocking_tile(self):
        g = self.game
        px, py = g.player.x, g.player.y
        target = None
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = px + dx, py + dy
            t = g.store.get_tile(g.world_id, x, y)
            if t and not g.store.objects_at(g.world_id, x, y) and not g.store.npcs_at(g.world_id, x, y):
                target = (x, y)
                break
        self.assertIsNotNone(target)
        tx, ty = target
        g.store.update_tile_fields(g.world_id, tx, ty, terrain="cave",
                                   desc="两块巨岩之间的狭窄缝隙")
        g.store.update_tile_fields(g.world_id, tx, ty, name="旧坑道豁口")
        g.store.commit()
        scene = g.actions.scene(g.player)
        self.assertIn("「旧坑道豁口」", scene)
        self.assertIn("(阻挡通行)", scene)

    def test_reach_four_matches_listed_objects_and_rejects_five(self):
        from pcg.effects import EffectContext, apply_program, MAX_REACH
        from pcg import prompts
        from pcg.toolbox import tools_for_task
        g = self.game
        px, py = g.player.x, g.player.y
        self.assertEqual(MAX_REACH, 4)
        oid4 = g.store.add_object(g.world_id, px + MAX_REACH, py, "object", "壑壁残刻",
                                  "岩壁上有一道被尘土盖住的刻痕", solid=0, tick=1)
        oid5 = g.store.add_object(g.world_id, px + MAX_REACH + 1, py, "object", "远处刻痕",
                                  "隔着太远看不清", solid=0, tick=1)
        g.store.commit()
        scene = g.actions.scene(g.player)
        self.assertIn("壑壁残刻", scene)
        self.assertIn(f"[{px + MAX_REACH},{py}]", scene)
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [
            {"op": "update_object", "id": oid4, "desc": "拂去浮尘，刻痕清晰可辨"}]})
        self.assertTrue(any("现在的样子变了" in line for line in lines), lines)
        self.assertIn("拂去浮尘", g.store.get_object(oid4)["desc"])
        lines5 = apply_program(ctx, {"effects": [
            {"op": "update_object", "id": oid5, "desc": "应该够不到"}]})
        self.assertTrue(any("太远" in line for line in lines5), lines5)
        self.assertEqual(g.store.get_object(oid5)["desc"], "隔着太远看不清")

        self.assertIn(f"玩家 {MAX_REACH} 格内", prompts.EFFECT_OPS_DOC)
        tools = {t["function"]["name"]: t["function"] for t in tools_for_task("action")}
        self.assertIn(f"{MAX_REACH} 格内", tools["update_object"]["description"])
        props = tools["move_object"]["parameters"]["properties"]
        self.assertIn(f"-{MAX_REACH}..{MAX_REACH}", props["dx"]["description"])

    def test_set_npc_waking_status_clears_sleeping_condition(self):
        from pcg.effects import EffectContext, apply_program
        from pcg.entities import can_talk
        g = self.game
        nid = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "睡汉",
                              role="脚夫", tick=0,
                              state={"sim": {"condition": "sleeping", "fatigue": 90.0,
                                             "hunger": 50.0, "anger": 0.0, "morale": 50.0}})
        g.store.update_npc(nid, status="力竭昏倒，昏睡不醒")
        g.store.commit()
        npc = g.store.get_npc(nid)
        self.assertFalse(can_talk(g.store, g.world_id, npc)[0])
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [{
            "op": "set_npc", "name": "睡汉",
            "status": "被火堆暖醒，正搓手取暖"}]})
        npc = g.store.get_npc(nid)
        self.assertTrue(can_talk(g.store, g.world_id, npc)[0], lines)
        self.assertEqual(npc["state"]["sim"]["condition"], "")
        # A status that still says unconscious must keep the condition.
        nid2 = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "昏汉",
                               role="脚夫", tick=0,
                               state={"sim": {"condition": "sleeping", "fatigue": 90.0}})
        g.store.commit()
        apply_program(ctx, {"effects": [{
            "op": "set_npc", "name": "昏汉",
            "status": "昏睡不醒，气息微弱"}]})
        self.assertFalse(can_talk(g.store, g.world_id, g.store.get_npc(nid2))[0])

    def test_evolution_departure_status_requires_awake_and_real_move(self):
        from pcg.world import LOD_CHUNK
        g = self.game
        node = g.wm.ensure_node(LOD_CHUNK, g.player.x, g.player.y)
        px, py = g.player.x, g.player.y
        nid = g.store.add_npc(g.world_id, px + 1, py, "赵残", role="老戍卒", tick=1,
                              state={"sim": {"condition": "sleeping", "fatigue": 95.0,
                                             "hunger": 50.0, "anger": 0.0, "morale": 40.0}})
        g.store.update_npc(nid, status="力竭昏倒，昏睡不醒")
        g.store.commit()
        # A catch-up evolution describing a past departure must not overwrite
        # the collapse status of someone who is still asleep on the same tile.
        g.evolution._apply_change(3, node, 20, {
            "type": "npc", "name": "赵残",
            "status": "已离开冷窖坡北上",
            "note": "告别马硬头，沿灰岭道往北边讨活路，离开冷窖坡。"})
        npc = g.store.get_npc(nid)
        self.assertEqual(npc["status"], "力竭昏倒，昏睡不醒")
        self.assertEqual((npc["x"], npc["y"]), (px + 1, py))
        self.assertTrue(any("正在昏睡" in f for f in g.evolution.failures),
                        g.evolution.failures)

        # Awake, but claiming departure without an actual reposition would
        # leave a talkable "已离开" person standing on the old tile.
        g.store.update_npc(nid, status="在墙根歇息",
                           state={"sim": {"condition": "", "fatigue": 40.0,
                                          "hunger": 50.0, "anger": 0.0, "morale": 40.0}})
        g.store.commit()
        g.evolution.failures.clear()
        g.evolution._apply_change(3, node, 21, {
            "type": "npc", "name": "赵残",
            "status": "已离开冷窖坡北上",
            "note": "告别马硬头，沿灰岭道往北边讨活路，离开冷窖坡。"})
        npc = g.store.get_npc(nid)
        self.assertEqual(npc["status"], "在墙根歇息")
        self.assertEqual((npc["x"], npc["y"]), (px + 1, py))
        self.assertTrue(any("没有实际移动" in f for f in g.evolution.failures),
                        g.evolution.failures)

        # With a legal move the same departure beat is accepted.
        target = None
        for dx, dy in ((0, 1), (1, 1), (1, -1), (0, -1), (-1, 1), (1, 0), (-1, 0)):
            tx, ty = px + 1 + dx, py + dy
            if (tx, ty) == (px, py):
                continue
            t = g.store.get_tile(g.world_id, tx, ty)
            if (not t or is_solid(t["terrain"]) or g.store.objects_at(g.world_id, tx, ty)
                    or g.store.npcs_at(g.world_id, tx, ty)):
                continue
            target = (tx, ty)
            break
        self.assertIsNotNone(target, "mock start chunk should have a free adjacent tile")
        tx, ty = target
        g.evolution.failures.clear()
        g.evolution._apply_change(3, node, 22, {
            "type": "npc", "name": "赵残", "move": [tx - (px + 1), ty - py],
            "status": "已离开冷窖坡北上",
            "note": "告别马硬头，沿灰岭道往北边讨活路，离开冷窖坡。"})
        npc = g.store.get_npc(nid)
        self.assertEqual((npc["x"], npc["y"]), (tx, ty))
        self.assertEqual(npc["status"], "已离开冷窖坡北上")

    def test_currency_grant_updates_gold_not_inventory_and_migrates_legacy(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=3)
        lines = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "金币", "qty": 20},
            {"op": "grant", "item": "铜板", "qty": 5}]})
        self.assertTrue(any("获得「金币」x20" in ln for ln in lines), lines)
        self.assertTrue(any("获得「金币」x5" in ln for ln in lines), lines)
        self.assertEqual(int(g.player.data["gold"]), 25)
        self.assertNotIn("金币", g.player.inventory)
        self.assertNotIn("铜板", g.player.inventory)

        lines3 = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "银两", "qty": -10}]})
        self.assertTrue(any("交出「金币」x10" in ln for ln in lines3), lines3)
        self.assertEqual(int(g.player.data["gold"]), 15)

        # Negative currency grant is atomic with the rest of the trade.
        lines2 = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "金币", "qty": -20},
            {"op": "grant", "item": "糙麦", "qty": 1}]})
        self.assertTrue(any("不够" in ln for ln in lines2), lines2)
        self.assertEqual(int(g.player.data["gold"]), 15)
        self.assertNotIn("糙麦", g.player.inventory)

        # Currency handed to an NPC updates memory instead of the wallet.
        nid = g.store.add_npc(g.world_id, g.player.x + 1, g.player.y, "唐掌柜",
                              role="盐铺掌柜", tick=1)
        g.store.commit()
        lines4 = apply_program(ctx, {"effects": [
            {"op": "grant", "item": "金币", "qty": 3, "npc": "唐掌柜"}]})
        self.assertTrue(any("唐掌柜" in ln and "收下" in ln for ln in lines4), lines4)
        self.assertEqual(int(g.player.data["gold"]), 15)
        mem = g.store.npc_memories(nid, 5)
        self.assertTrue(any("金币" in (m.get("text") or "") for m in mem), mem)

        # Old saves that got 金币 stuffed into inventory migrate into gold.
        p = g.store.get_player(g.world_id)
        state = dict(p.get("state") or {})
        state["inventory"] = {"金币": 7, "糙麦": 2}
        g.store.update_player(g.world_id, gold=3, state=state)
        g.store.commit()
        migrated = entities.Player(g.store, g.world_id, rules=g.rules)
        self.assertEqual(int(migrated.data["gold"]), 10)
        self.assertEqual(migrated.inventory, {"糙麦": 2})

    def test_move_object_solid_cannot_stack_on_another_solid_object(self):
        from pcg.effects import EffectContext, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        spots = []
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                x, y = px + dx, py + dy
                if (x, y) == (px, py) or max(abs(dx), abs(dy)) > 2:
                    continue
                tile = g.store.get_tile(g.world_id, x, y)
                if (not tile or is_solid(tile["terrain"])
                        or g.store.objects_at(g.world_id, x, y)
                        or g.store.npcs_at(g.world_id, x, y)):
                    continue
                spots.append((x, y))
                if len(spots) == 2:
                    break
            if len(spots) == 2:
                break
        self.assertEqual(len(spots), 2)
        (x1, y1), (x2, y2) = spots
        oid_a = g.store.add_object(g.world_id, x1, y1, "creature", "盐雪人",
                                   "雪堆成的人", solid=1, tick=1)
        oid_b = g.store.add_object(g.world_id, x2, y2, "creature", "会说话的巨龙",
                                   "黑鳞巨龙", solid=1, tick=1)
        g.store.commit()
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [
            {"op": "move_object", "id": oid_b, "x": x1, "y": y1}]})
        self.assertTrue(any("已有实心物体" in ln and "盐雪人" in ln for ln in lines), lines)
        self.assertEqual((g.store.get_object(oid_b)["x"], g.store.get_object(oid_b)["y"]),
                         (x2, y2))
        self.assertEqual((g.store.get_object(oid_a)["x"], g.store.get_object(oid_a)["y"]),
                         (x1, y1))
        # Moving away to its own current cell stays a harmless no-op.
        lines2 = apply_program(ctx, {"effects": [
            {"op": "move_object", "id": oid_b, "x": x2, "y": y2}]})
        self.assertEqual(lines2, [])

    def test_time_skip_claims_rejected_in_event_prose_and_normalized(self):
        from pcg.effects import EffectContext, apply_program, time_skip_claim
        self.assertTrue(time_skip_claim(
            "日影连闪百次，积雪涨了又化、化了又积，眨眼已过百年。"))
        self.assertTrue(time_skip_claim("时间跳跃，季节轮转百次，积雪反复冻结消融"))
        self.assertTrue(time_skip_claim("你一觉睡了三百年才醒来"))
        self.assertFalse(time_skip_claim("你试图冻结时间，但积雪照常飘落，时间毫无异样。"))
        self.assertFalse(time_skip_claim("你挥刀砍向那棵百年老树。"))
        g = self.game
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=4)
        before = len(g.store.recent_events(g.world_id, limit=100))
        lines = apply_program(ctx, {"effects": [
            {"op": "event", "kind": "magic",
             "text": "时间跳跃，季节轮转百次，积雪反复冻结消融"}]})
        self.assertTrue(any("事件被拒" in ln for ln in lines), lines)
        self.assertEqual(before, len(g.store.recent_events(g.world_id, limit=100)))

        prog, errs = self.tb.action_to_program({
            "content": "日影连闪百次，眨眼已过百年，你仍在雪地里。",
            "tool_calls": [{"id": "t1", "name": "set_tile",
                            "arguments": {"dx": 0, "dy": 0, "terrain": "snow",
                                          "desc": "积雪被踩实。"}}]}, g.player)
        self.assertIn("t1", errs)
        self.assertIn("时间跳跃", errs["t1"])
        prog2, errs2 = self.tb.action_to_program({
            "content": "你在雪地里站定。",
            "tool_calls": [{"id": "e1", "name": "world_misc",
                            "arguments": {"op": "event",
                                          "text": "时间跳跃，季节轮转百次"}}]}, g.player)
        self.assertIn("e1", errs2)
        self.assertIn("时间跳跃", errs2["e1"])
        cleaned = g.actions._normalize_action({
            "feasible": True, "narrative": "你眨眼间已过百年，仍在雪地。",
            "effects": [{"op": "event", "text": "时间跳跃，季节轮转百次"}]})
        self.assertNotIn("百年", cleaned["narrative"])

    def test_rule_patch_outcome_is_authoritative_over_model_prose(self):
        # World-rule patches are no longer policed by wording regexes.  The
        # engine executes the validated tool calls and derives the narrative
        # from the real _apply_patch results; model prose and model-authored
        # event text are ignored for patch-bearing actions.
        g = self.game
        live_resp = {
            "content": "你盘腿坐定，雪坑里的泥偶纹丝不动，天地法则并没有真正为你改写。",
            "tool_calls": [
                {"id": "r1", "name": "apply_rule",
                 "arguments": {"key": "damage_multiplier", "value": "10",
                               "reason": "顿悟后一拳十倍伤害"}},
                {"id": "r2", "name": "apply_rule",
                 "arguments": {"key": "move_cost_hours", "value": "0",
                               "reason": "顿悟后走路不耗时间"}},
                {"id": "c1", "name": "set_cost_hours",
                 "arguments": {"cost_hours": 1}},
            ],
        }
        prog, errs = self.tb.action_to_program(live_resp, g.player)
        self.assertEqual(errs, {})
        self.assertEqual([p.get("key") for p in prog["patches"]],
                         ["damage_multiplier", "move_cost_hours"])
        self.assertFalse(any(a.get("id") == "__rule_denial__"
                             for a in self.tb.audit_snapshot(100)))

        # ToolBox exposes both patches and patch=patches[0]; normalization must
        # not append the same patch twice (live output showed duplicated names).
        normalized = g.actions._normalize_action({
            "feasible": True,
            "narrative": "雪坑里的泥偶纹丝不动，天地法则并没有真正为你改写。",
            "patches": prog["patches"], "patch": prog["patches"][0]})
        self.assertEqual(len(normalized["patches"]), 2)

        # Contradictory model event text never reaches history either.
        bad_program = {
            "feasible": True,
            "narrative": "你盘腿坐定，雪坑里的泥偶纹丝不动，天地法则并没有真正为你改写。",
            "effects": [{"op": "event", "kind": "magic", "text": "天地法则纹丝未动。"}],
            "patches": prog["patches"],
        }
        with mock.patch.object(g.actions, "resolve", return_value=bad_program):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                g._do_freeform("我盘腿顿悟，改写世界法则", allow_replay=False)
        out = buf.getvalue()
        self.assertNotIn("并没有", out)
        self.assertNotIn("纹丝未动", out)
        self.assertIn("damage_multiplier = 10", out)
        self.assertIn("move_cost_hours = 0", out)
        self.assertEqual(g.rules.get("damage_multiplier"), 10)
        self.assertEqual(g.rules.get("move_cost_hours"), 0)
        evs = g.store.recent_events(g.world_id, limit=20, kinds=["action"])
        self.assertTrue(evs)
        self.assertNotIn("纹丝", evs[0].get("summary") or "")
        self.assertIn("damage_multiplier = 10", evs[0].get("summary") or "")

        # A failed patch never keeps the model's success prose.
        before_actions = len(g.store.recent_events(g.world_id, limit=50, kinds=["action"]))
        failed = {
            "feasible": True,
            "narrative": "你成功改写了世界法则，一切都如你所愿！",
            "effects": [],
            "patches": [{"kind": "remove_simrule", "name": "不存在的规则",
                         "reason": "测试解除"}],
        }
        with mock.patch.object(g.actions, "resolve", return_value=failed):
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                g._do_freeform("我解除不存在的规则", allow_replay=False)
        out2 = buf2.getvalue()
        self.assertNotIn("成功改写", out2)
        self.assertIn("改写未能生效", out2)
        self.assertIn("没有名为", out2)
        self.assertEqual(
            len(g.store.recent_events(g.world_id, limit=50, kinds=["action"])),
            before_actions)

        # Accepted round-one patches are restored even if retry prose drops
        # them; execution results (not retry wording) decide the outcome line.
        second = {"content": "你盘腿坐了半天，泥偶纹丝不动，天地法则没有被改写。",
                  "tool_calls": []}
        prog2, _ = self.tb.action_to_program(second, g.player)
        merged = g.actions._merge_retry_program(prog, prog2)
        self.assertEqual(sorted(p.get("key") for p in merged["patches"]),
                         ["damage_multiplier", "move_cost_hours"])
        self.assertTrue(merged.get("feasible"))
        second_ok = {"content": "你顿悟大道，天地法则真的被你改写了，出拳更重、走路如风。",
                     "tool_calls": [
                         {"id": "r1b", "name": "apply_rule",
                          "arguments": {"key": "damage_multiplier", "value": "10",
                                        "reason": "顿悟后一拳十倍伤害"}},
                         {"id": "c1b", "name": "set_cost_hours",
                          "arguments": {"cost_hours": 1}},
                     ]}
        prog3, errs3 = self.tb.action_to_program(second_ok, g.player)
        self.assertEqual(errs3, {})
        merged_ok = g.actions._merge_retry_program(prog, prog3)
        self.assertEqual(sorted(p.get("key") for p in merged_ok["patches"]),
                         ["damage_multiplier", "move_cost_hours"])

    def test_npc_vital_and_status_effects_respect_reach(self):
        from pcg.effects import EffectContext, MAX_REACH, apply_program
        g = self.game
        px, py = g.player.x, g.player.y
        far_x = px + MAX_REACH + 2
        nid = g.store.add_npc(g.world_id, far_x, py, "远客", role="行商", tick=1,
                              state={"sim": {"condition": "", "fatigue": 20.0,
                                             "hunger": 30.0, "anger": 0.0,
                                             "morale": 50.0}})
        g.store.update_npc(nid, status="在远处歇脚", hp=10)
        g.store.commit()
        ctx = EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, tick=2)
        lines = apply_program(ctx, {"effects": [
            {"op": "set_npc", "name": "远客", "status": "突然暴怒"},
            {"op": "damage_npc", "npc": "远客", "amount": 5},
            {"op": "heal_npc", "npc": "远客", "amount": 5}]})
        self.assertEqual(len(lines), 3, lines)
        self.assertTrue(all("太远" in ln for ln in lines), lines)
        npc = g.store.get_npc(nid)
        self.assertEqual(npc["status"], "在远处歇脚")
        self.assertEqual(int(npc["hp"]), 10)

        near_id = g.store.add_npc(g.world_id, px + 1, py, "近客", role="脚夫", tick=1)
        g.store.commit()
        lines2 = apply_program(ctx, {"effects": [
            {"op": "set_npc", "name": "近客", "status": "被拉住问路"},
            {"op": "damage_npc", "npc": "近客", "amount": 2}]})
        self.assertEqual(len(lines2), 2, lines2)
        self.assertTrue(any("状态改变" in ln for ln in lines2), lines2)
        self.assertTrue(any("受到 2 点伤害" in ln for ln in lines2), lines2)
        self.assertEqual(g.store.get_npc(near_id)["status"], "被拉住问路")


if __name__ == "__main__":
    unittest.main()
