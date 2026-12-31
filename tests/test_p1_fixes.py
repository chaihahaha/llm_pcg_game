"""Acceptance tests for the P1 fixes (F-20 .. F-24).

Covers story refs/geography (F-20), learned-action replay/cost/collision
(F-21), evolution baselines + audit (F-22), ghost relation/memory rejection
(F-23) and the unified time wording (F-24).  All tests run on the mock
backend with a fresh database.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pcg import observe, prompts  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.effects import EffectContext, apply_program  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.terrain import is_solid  # noqa: E402
from pcg.world import LOD_CHUNK, LOD_REGION, LOD_ZONE  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


class P1Base(unittest.TestCase):
    def setUp(self):
        cfg = load_config(None, {
            "llm": {"mock": True, "cache": False,
                    "cache_path": fresh("test_p1_cache.db")},
            "game": {"db_path": fresh("test_p1.db")},
            "evolution": {"enabled": False},
        })
        self.game = Game(cfg)
        self.game.auto_story = False
        self.game.new_world(seed=31)

    def tearDown(self):
        self.game.close()

    # ---- helpers
    def ctx(self):
        g = self.game
        return EffectContext(g.store, g.world_id, g.wm, g.rules, g.player, g.tick(),
                             narrator=g.narrator, actions=g.actions, logger=g.logger)

    def chunk(self):
        g = self.game
        c = g.store.get_node(g.world_id, LOD_CHUNK, (g.player.x // 16) * 16,
                             (g.player.y // 16) * 16)
        return c or g.store.nodes_of_lod(g.world_id, LOD_CHUNK)[0]

    def run_line(self, line: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.game.execute(line)
        return buf.getvalue()

    def free_tile(self, near_x: int, near_y: int, radius: int = 3) -> tuple:
        g = self.game
        for r in range(1, radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    x, y = near_x + dx, near_y + dy
                    if (x, y) == (g.player.x, g.player.y):
                        continue
                    tile = g.store.get_tile(g.world_id, x, y)
                    if not tile or is_solid(tile["terrain"]):
                        continue
                    if g.store.npcs_at(g.world_id, x, y):
                        continue
                    if any(o.get("solid") for o in g.store.objects_at(g.world_id, x, y)):
                        continue
                    return x, y
        raise AssertionError("no free tile near player")


# =========================================================== F-20 story refs
class TestStoryRefsF20(P1Base):
    def test_geography_and_roster_are_injected_into_story_prompt(self):
        g = self.game
        px, py = g.player.x, g.player.y
        # local NPC / object to guarantee non-empty roster
        ox, oy = self.free_tile(px, py)
        npc_name = "本地甲"
        g.store.add_npc(g.world_id, ox, oy, npc_name, race="人族", role="铁匠")
        g.store.commit()
        geo = g.narrator.story_geography(g.player)
        for lod in (LOD_REGION, LOD_ZONE, LOD_CHUNK):
            nx, ny, _ = g.wm.bbox(lod, px, py)
            node = g.store.get_node(g.world_id, lod, nx, ny)
            if node:
                self.assertIn(node["name"], geo)
        roster = g.narrator.story_roster(g.player)
        self.assertIn(npc_name, roster)
        text = prompts.story_task(1, "玩家简报", "世界背景", "", "", geography=geo,
                                  roster=roster)
        self.assertIn("当前地理与周边", text)
        self.assertIn("本地名录", text)
        self.assertIn(npc_name, text)
        self.assertIn("refs", text)
        self.assertIn("ensure_entity", text)

    def test_unknown_ref_triggers_one_retry_with_feedback(self):
        g = self.game
        npc = g.store.list_npcs(g.world_id)[0]
        seen = []

        def fake_json(msgs, **kw):
            seen.append("\n".join(m["content"] for m in msgs))
            if len(seen) == 1:
                return {"title": "雾中任务", "summary": "s", "objective": "o",
                        "stakes": "st", "hint": "h",
                        "refs": [{"kind": "npc", "name": "幽灵甲"}],
                        "ensure_entity": []}
            return {"title": "真实任务", "summary": "s2", "objective": "o2",
                    "stakes": "st2", "hint": "h2",
                    "refs": [{"kind": "npc", "name": npc["name"]}],
                    "ensure_entity": []}

        with mock.patch.object(g.llm, "native_tools", False), \
                mock.patch.object(g.llm, "json", side_effect=fake_json):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertEqual(len(seen), 2)
        self.assertIn("幽灵甲", seen[1])
        self.assertIn("上一次输出的问题", seen[1])
        self.assertIsNotNone(quest)
        self.assertEqual(quest["title"], "真实任务")
        self.assertEqual(quest["data"]["refs"], [{"kind": "npc", "name": npc["name"]}])
        self.assertFalse(any(n["name"] == "幽灵甲" for n in g.store.list_npcs(g.world_id)))

    def test_persistently_unknown_refs_never_land_new_names(self):
        g = self.game
        calls = {"n": 0}

        def fake_json(msgs, **kw):
            calls["n"] += 1
            return {"title": "坏任务", "summary": "s", "objective": "o",
                    "stakes": "st", "hint": "h",
                    "refs": [{"kind": "npc", "name": "查无此人"}],
                    "ensure_entity": [{"name": "传令兵甲", "race": "人族",
                                       "role": "传令兵", "dx": 1, "dy": 0}]}

        with mock.patch.object(g.llm, "native_tools", False), \
                mock.patch.object(g.llm, "json", side_effect=fake_json):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertEqual(calls["n"], 2)
        names = {n["name"] for n in g.store.list_npcs(g.world_id, alive_only=False)}
        self.assertNotIn("传令兵甲", names)
        self.assertNotIn("查无此人", names)
        self.assertEqual(quest["data"]["refs"], [])
        self.assertTrue(any("未知名" in m for m in g.rules.failures))

    def test_ensure_entity_is_materialized_near_player_and_referenced(self):
        g = self.game
        px, py = g.player.x, g.player.y
        calls = {"n": 0}

        def fake_json(msgs, **kw):
            calls["n"] += 1
            return {"title": "传令兵", "summary": "s", "objective": "o",
                    "stakes": "st", "hint": "h",
                    "refs": [{"kind": "npc", "name": "传令兵乙"}],
                    "ensure_entity": [{"name": "传令兵乙", "race": "人族",
                                       "role": "信使", "personality": "谨慎",
                                       "appearance": "风尘仆仆", "dx": 0, "dy": 1}]}

        with mock.patch.object(g.llm, "native_tools", False), \
                mock.patch.object(g.llm, "json", side_effect=fake_json):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertEqual(calls["n"], 1)
        created = [n for n in g.store.list_npcs(g.world_id) if n["name"] == "传令兵乙"]
        self.assertEqual(len(created), 1)
        n = created[0]
        self.assertLessEqual(max(abs(n["x"] - px), abs(n["y"] - py)), 3)
        self.assertEqual((n.get("state") or {}).get("origin"), "story")
        self.assertIn({"kind": "npc", "name": "传令兵乙"}, quest["data"]["refs"])


# ==================================================== F-21 learned actions
class TestLearnedActionsF21(P1Base):
    def test_only_exact_do_name_or_title_replays(self):
        g = self.game
        ok, _ = g.actions.learn({
            "name": "dig", "title": "向下挖掘", "narrative": "挖了一下。",
            "cost_hours": 1,
            "effects": [{"op": "event", "kind": "discovery", "text": "挖了一下"}],
        }, tick=1, player=g.player)
        self.assertTrue(ok)
        self.assertIsNone(g.actions.try_learned("我随手 dig 了一下，然后说：你好", g.player))
        self.assertIsNone(g.actions.try_learned("向下挖掘吧", g.player))
        self.assertIsNotNone(g.actions.try_learned("向下挖掘！", g.player))
        self.assertIsNotNone(g.actions.try_learned("  dig  ", g.player))

    def test_replay_uses_relative_coords_uses_counter_and_no_llm(self):
        g = self.game
        px, py = g.player.x, g.player.y
        ok, _ = g.actions.learn({
            "name": "dig2", "title": "试探挖掘", "narrative": "你又挖了一下。",
            "cost_hours": 99,
            "effects": [
                {"op": "set_tile", "x": px, "y": py, "terrain": "cave", "name": "井口"},
                {"op": "create_object", "x": px, "y": py, "kind": "object", "solid": 0,
                 "name": "湿土堆", "desc": "挖出来的土。"},
            ],
        }, tick=1, player=g.player)
        self.assertTrue(ok)
        stored = g.store.get_action(g.world_id, "dig2")
        eff0 = stored["spec"]["effects"][0]
        self.assertEqual((eff0.get("dx"), eff0.get("dy")), (0, 0))
        self.assertNotIn("x", eff0)
        self.assertNotIn("y", eff0)
        self.assertEqual(stored["spec"]["cost_hours"], 3)  # set_tile 2 + create_object 1

        old_tile = g.store.get_tile(g.world_id, px, py)
        # replay at a different tile resolves dx/dy against the *current* pos
        moved = SimpleNamespace(x=px + 1, y=py)
        prog, _row = g.actions.try_learned("试探挖掘", moved)
        ctx2 = EffectContext(g.store, g.world_id, g.wm, g.rules, moved, 2,
                             narrator=g.narrator, actions=g.actions, logger=g.logger)
        apply_program(ctx2, prog)
        new_tile = g.store.get_tile(g.world_id, px + 1, py)
        self.assertEqual(new_tile["terrain"], "cave")
        self.assertEqual(new_tile["name"], "井口")
        self.assertEqual(g.store.get_tile(g.world_id, px, py)["terrain"],
                         old_tile["terrain"])

        calls = g.llm.stats["calls"]
        out1 = self.run_line("do 试探挖掘")
        self.assertIn("复用已学会的动作", out1)
        self.assertEqual(g.llm.stats["calls"], calls)
        self.assertEqual(g.store.get_action(g.world_id, "dig2")["uses"], 1)

        out2 = self.run_line("do 试探挖掘")
        self.assertIn("已经在这里了", out2)
        self.assertEqual(len([o for o in g.store.objects_at(g.world_id, px, py)
                              if o["name"] == "湿土堆"]), 1)
        self.assertEqual(g.llm.stats["calls"], calls)
        self.assertEqual(g.store.get_action(g.world_id, "dig2")["uses"], 2)

    def test_bare_action_name_is_not_replayed(self):
        g = self.game
        g.actions.learn({
            "name": "dig", "title": "向下挖掘", "narrative": "挖。", "cost_hours": 1,
            "effects": [{"op": "event", "kind": "discovery", "text": "挖了一下"}],
        }, tick=1, player=g.player)
        calls = g.llm.stats["calls"]
        out = self.run_line("dig")   # unknown command -> freeform, no replay
        self.assertNotIn("复用已学会的动作", out)
        self.assertGreater(g.llm.stats["calls"], calls)
        self.assertEqual(g.store.get_action(g.world_id, "dig")["uses"], 0)

    def test_cost_table_clamps_model_hours_downward_only(self):
        g = self.game
        prog = {"effects": [{"op": "set_tile"}, {"op": "create_object"},
                            {"op": "destroy_object"}]}
        self.assertEqual(g.actions.program_cost(dict(prog, cost_hours=99)), 4)
        self.assertEqual(g.actions.program_cost(prog), 4)
        self.assertEqual(g.actions.program_cost(dict(prog, cost_hours=1)), 1)
        g.rules.set_rule("action_cost_multiplier", 2.0, reason="test", tick=1)
        self.assertEqual(g.actions.program_cost(prog), 8)
        # learned payload stores clamped pre-multiplier hours
        g.actions.learn({"name": "a1", "title": "A1", "cost_hours": 99,
                         "effects": [{"op": "set_tile", "dx": 0, "dy": 0,
                                      "terrain": "cave"}]}, tick=1, player=g.player)
        self.assertEqual(g.store.get_action(g.world_id, "a1")["spec"]["cost_hours"], 2)
        g.actions.learn({"name": "a2", "title": "A2", "cost_hours": 1,
                         "effects": [{"op": "set_tile", "dx": 0, "dy": 0,
                                      "terrain": "cave"}]}, tick=1, player=g.player)
        self.assertEqual(g.store.get_action(g.world_id, "a2")["spec"]["cost_hours"], 1)

    def test_replay_and_effects_do_reach_and_collision_checks(self):
        g = self.game
        ctx = self.ctx()
        px, py = g.player.x, g.player.y
        # out of reach absolute coord -> ignored
        far = px + 10
        lines = apply_program(ctx, {"effects": [
            {"op": "set_tile", "x": far, "y": py, "terrain": "lava"},
            {"op": "create_object", "x": far, "y": py, "kind": "rock", "name": "远石"},
        ]})
        self.assertEqual(lines, [])
        self.assertFalse(any(o["name"] == "远石" for o in g.store.list_objects(g.world_id)))

        free = self.free_tile(px, py)
        g.store.add_npc(g.world_id, free[0], free[1], "占位者")
        g.store.commit()
        # solid terrain on an NPC tile is rejected
        lines = apply_program(ctx, {"effects": [
            {"op": "set_tile", "x": free[0], "y": free[1], "terrain": "cave"}]})
        self.assertIn("占位者", lines[0])
        self.assertNotEqual(g.store.get_tile(g.world_id, free[0], free[1])["terrain"], "cave")
        # create_npc collides with player / npc / solid terrain
        lines = apply_program(ctx, {"effects": [
            {"op": "create_npc", "x": px, "y": py, "name": "叠身者"},
            {"op": "create_npc", "x": free[0], "y": free[1], "name": "撞人者"},
        ]})
        self.assertEqual(len(lines), 2)
        names = {n["name"] for n in g.store.list_npcs(g.world_id)}
        self.assertNotIn("叠身者", names)
        self.assertNotIn("撞人者", names)
        # solid object cannot be placed on player or on an existing solid object
        solid_tile = self.free_tile(px, py)
        oid = g.store.add_object(g.world_id, solid_tile[0], solid_tile[1], "rock", "旧石",
                                 solid=1)
        g.store.commit()
        lines = apply_program(ctx, {"effects": [
            {"op": "create_object", "x": px, "y": py, "kind": "rock", "name": "脚下石"},
            {"op": "create_object", "x": solid_tile[0], "y": solid_tile[1],
             "kind": "rock", "name": "叠石"},
        ]})
        self.assertEqual(len(lines), 2)
        self.assertTrue(all("无法" in line for line in lines))
        # duplicate alive same name same tile is rejected, not stacked
        apply_program(ctx, {"effects": [
            {"op": "create_object", "x": px + 1, "y": py, "kind": "object", "solid": 0,
             "name": "土堆"}]})
        lines = apply_program(ctx, {"effects": [
            {"op": "create_object", "x": px + 1, "y": py, "kind": "object", "solid": 0,
             "name": "土堆"}]})
        self.assertIn("已经在这里了", lines[0])
        self.assertEqual(len([o for o in g.store.objects_at(g.world_id, px + 1, py)
                              if o["name"] == "土堆"]), 1)
        # move_player into solid terrain fails without moving
        solid_terrain_tile = self.free_tile(px, py)
        g.store.update_tile_fields(g.world_id, solid_terrain_tile[0], solid_terrain_tile[1],
                                   terrain="mountain")
        g.store.commit()
        lines = apply_program(ctx, {"effects": [
            {"op": "move_player", "x": solid_terrain_tile[0],
             "y": solid_terrain_tile[1]}]})
        self.assertIn("无法移动", lines[0])
        self.assertEqual((g.player.x, g.player.y), (px, py))
        _ = oid


# ============================================== F-22 evolution baselines
class TestEvolutionBaselinesF22(P1Base):
    def test_neighbor_digest_carries_old_object_and_tile_baseline(self):
        g = self.game
        ch = self.chunk()
        px, py = g.player.x, g.player.y
        g.store.add_object(g.world_id, px, py, "water", "老水潭", "水面下降了一截",
                           state={"last_desc": "水面齐腰"}, tick=1)
        g.store.update_tile_fields(g.world_id, px, py, terrain="shallow",
                                   desc="水退后露出石滩", updated_tick=1,
                                   data={"detail": "水退后露出石滩"})
        g.store.commit()
        digest = g.evolution._neighbor_digest(LOD_CHUNK, ch)
        self.assertIn("老水潭", digest)
        self.assertIn("（旧貌：水面齐腰）", digest)
        self.assertIn("有描写的格子", digest)
        self.assertIn("水退后露出石滩", digest)

    def test_tile_rewrite_appends_baseline_and_npc_status_keeps_prev(self):
        g = self.game
        ch = self.chunk()
        tx, ty = self.free_tile(g.player.x, g.player.y)
        g.store.update_tile_fields(g.world_id, tx, ty, terrain="shallow",
                                   desc="水面齐腰", updated_tick=1)
        g.store.commit()
        g.evolution._apply_change(LOD_CHUNK, ch, 100, {
            "type": "tile", "x": tx, "y": ty, "terrain": "shallow",
            "desc": "水面较此前降低", "detail": "水面较此前降低"})
        tile = g.store.get_tile(g.world_id, tx, ty)
        self.assertIn("（原为：水面齐腰）", tile["desc"])

        npc = g.store.list_npcs(g.world_id)[0]
        g.store.update_npc(npc["id"], status="昏迷中", updated_tick=1)
        g.store.commit()
        g.evolution._apply_change(LOD_CHUNK, ch, 110, {
            "type": "npc", "name": npc["name"], "status": "重伤"})
        fresh_npc = g.store.get_npc(npc["id"])
        self.assertEqual(fresh_npc["status"], "重伤")
        self.assertEqual((fresh_npc.get("state") or {}).get("prev_status"), "昏迷中")
        line = g.evolution._npc_line(fresh_npc)
        self.assertIn("状态重伤", line)
        self.assertIn("旧状态：昏迷中", line)

    def test_audit_flags_rewrite_without_baseline_and_passes_with_one(self):
        g = self.game
        npc = g.store.list_npcs(g.world_id)[0]
        g.store.update_npc(npc["id"], status="再次昏迷", state={})
        g.store.commit()
        found = [f for f in observe.audit_deterministic(g)
                 if f["check"] == "unsupported_rewrite" and f["where"] == npc["name"]]
        self.assertTrue(found)
        g.store.update_npc(npc["id"], status="再次昏迷", state={"prev_status": "昏迷"})
        g.store.commit()
        found2 = [f for f in observe.audit_deterministic(g)
                  if f["check"] == "unsupported_rewrite" and f["where"] == npc["name"]]
        self.assertFalse(found2)


# ============================================ F-23 ghost relation/memory
class TestGhostEndpointsF23(P1Base):
    def test_effects_ghost_relation_and_memory_are_rejected_and_recorded(self):
        g = self.game
        ctx = self.ctx()
        npcs = g.store.list_npcs(g.world_id)
        self.assertGreaterEqual(len(npcs), 2)
        a, b = npcs[0]["name"], npcs[1]["name"]
        g.rules.failures.clear()
        lines = apply_program(ctx, {"effects": [
            {"op": "relation", "a_kind": "npc", "a_name": a, "b_kind": "npc",
             "b_name": "幽灵甲", "kind": "盟友", "value": 2, "note": "测试"},
            {"op": "relation", "a_kind": "npc", "a_name": a, "b_kind": "object",
             "b_name": "某物", "kind": "盟友", "value": 1},
            {"op": "memory", "npc": "幽灵乙", "kind": "fact", "text": "不该写入"},
            {"op": "memory", "npc": a, "kind": "fact", "about": "灰雾",
             "text": "不该写入"},
        ]})
        self.assertEqual(len(lines), 4)
        self.assertTrue(all("被拒" in line for line in lines), lines)
        self.assertEqual(g.store.list_relations(g.world_id, name="幽灵甲"), [])
        self.assertFalse(any("幽灵甲" in r["a_name"] + r["b_name"]
                             for r in g.store.list_relations(g.world_id)))
        for n in npcs:
            self.assertFalse(any("不该写入" in m["text"]
                                 for m in g.store.npc_memories(n["id"])))
        joined = " ".join(g.rules.failures)
        self.assertIn("幽灵甲", joined)
        self.assertIn("幽灵乙", joined)
        self.assertIn("灰雾", joined)

        # existing endpoints still work
        lines = apply_program(ctx, {"effects": [
            {"op": "relation", "a_kind": "npc", "a_name": a, "b_kind": "npc",
             "b_name": b, "kind": "盟友", "value": 2, "note": "真实关系"},
            {"op": "memory", "npc": a, "kind": "fact", "about": b,
             "text": "记住了真实的人"},
        ]})
        self.assertTrue(any("关系变化" in line for line in lines), lines)
        rels = g.store.relations_for(g.world_id, "npc", a)
        self.assertTrue(any(r["other_name"] == b for r in rels))
        mems = g.store.npc_memories(npcs[0]["id"])
        self.assertTrue(any("记住了真实的人" in m["text"] for m in mems))

    def test_evolution_ghost_relation_and_memory_record_failure(self):
        g = self.game
        ch = self.chunk()
        npc = g.store.list_npcs(g.world_id)[0]
        g.rules.failures.clear()
        g.evolution._apply_change(LOD_CHUNK, ch, 120, {
            "type": "relation", "a_kind": "npc", "a_name": npc["name"],
            "b_kind": "npc", "b_name": "断指凯尔", "kind": "死敌", "value": -3,
            "note": "虚构"})
        g.evolution._apply_change(LOD_CHUNK, ch, 120, {
            "type": "relation", "a_kind": "monster", "a_name": "某怪",
            "b_kind": "npc", "b_name": npc["name"], "kind": "死敌", "value": -3})
        g.evolution._apply_change(LOD_CHUNK, ch, 120, {
            "type": "memory", "name": "幽灵丙", "kind": "fact", "text": "不该写入"})
        g.evolution._apply_change(LOD_CHUNK, ch, 120, {
            "type": "memory", "name": npc["name"], "kind": "fact", "about": "灰雾",
            "text": "不该写入"})
        self.assertEqual(g.store.list_relations(g.world_id, name="断指凯尔"), [])
        self.assertFalse(any("不该写入" in m["text"]
                             for m in g.store.npc_memories(npc["id"])))
        joined = " ".join(g.rules.failures)
        self.assertIn("断指凯尔", joined)
        self.assertIn("幽灵丙", joined)
        self.assertIn("灰雾", joined)
        self.assertIn("端点类型", joined)


# ================================================== F-24 time wording/bounds
class TestTimeDriftF24(P1Base):
    def test_evolve_leap_wording_is_unified(self):
        text = prompts.evolve_task("区域", 7, "范围", "", "", "", hour=0, day=41,
                                   allow_tiles=False, elapsed_hours=40 * 24,
                                   period_hours=24, bbox=(0, 0, 10, 10))
        self.assertIn("已过去 40 天（960 小时），从第 1 天到第 41 天", text)
        self.assertIn("不得提及第 42 天", text)
        # a huge leap from a fresh world must clamp to day 1, not negative days
        text2 = prompts.evolve_task("区域", 7, "范围", "", "", "", hour=12, day=2,
                                    allow_tiles=False, elapsed_hours=5000,
                                    period_hours=24, bbox=(0, 0, 10, 10))
        self.assertIn("从第 1 天到第 2 天", text2)
        self.assertNotIn("第 0 天", text2)
        self.assertNotIn("第 -", text2)

    def test_evolve_event_ticks_are_spread_and_clamped_to_window(self):
        g = self.game
        ch = self.chunk()
        data = {"summary": "一段时间的演化", "events": [
            {"kind": "economy", "text": "早期集市兴旺起来"},
            {"kind": "conflict", "text": "中期商路被劫掠"},
            {"kind": "politics", "text": "后期领主派兵清剿"},
        ]}
        created = g.evolution._apply(LOD_CHUNK, ch, 480, data, elapsed_hours=240)
        ticks = [e["tick"] for e in created]
        self.assertEqual(len(ticks), 3)
        self.assertTrue(all(240 <= t <= 480 for t in ticks), ticks)
        self.assertEqual(ticks, sorted(ticks))
        self.assertEqual(len(set(ticks)), 3)
        # leap from a fresh world: no event may be stamped before tick 0
        created2 = g.evolution._apply(LOD_CHUNK, ch, 48, data, elapsed_hours=960)
        ticks2 = [e["tick"] for e in created2]
        self.assertTrue(all(0 <= t <= 48 for t in ticks2), ticks2)
        self.assertEqual(ticks2, sorted(ticks2))

    def test_narrator_facts_carry_day_and_hour(self):
        line = prompts.fact_to_chinese({
            "tick": 27, "kind": "sim",
            "data": {"action": "collapsed", "actor": "饿汉", "cause": "fatigue"}})
        self.assertIn("第2天03时", line)
        self.assertIn("饿汉", line)
        self.assertIn("力竭昏倒", line)


if __name__ == "__main__":
    unittest.main()
