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


if __name__ == "__main__":
    unittest.main()
