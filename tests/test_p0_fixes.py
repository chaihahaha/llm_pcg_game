"""Acceptance tests for the P0 fixes (F-01 .. F-17).

Every test targets a defect that was observed either in the 9931 real-model
evaluation or in ``tmp/bug_probe.py``; they run entirely against the mock
backend and a fresh database.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pcg import prompts, render  # noqa: E402
from pcg.config import DEFAULTS, load_config  # noqa: E402
from pcg.effects import EffectContext, apply_program  # noqa: E402
from pcg.entities import can_talk  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.rules import RuntimeRules  # noqa: E402
from pcg.sandbox import SandboxError, compile_hook, validate_code  # noqa: E402
from pcg.sim import (COND_SLEEPING, mood_label, normalize_mood, sim_state)  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


def sim_state_dict(**kw) -> dict:
    base = {
        "hunger": 5.0, "fatigue": 5.0, "anger": 0.0, "morale": 50.0,
        "meal_tick": 0, "mood_override": "", "mood_override_tick": -10 ** 9,
        "goal": "", "condition": "", "starving_since": -1, "warned": [],
    }
    base.update(kw)
    return {"sim": base}


class P0Base(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None, {
            "llm": {"mock": True, "cache": False,
                    "cache_path": fresh("test_p0_cache.db")},
            "game": {"db_path": fresh("test_p0.db")},
            "evolution": {"enabled": False},
        })
        self.game = Game(self.cfg)
        self.game.auto_story = False
        self.game.new_world(seed=11)

    def tearDown(self):
        self.game.close()

    # common helpers -----------------------------------------------------
    def ctx(self):
        return EffectContext(self.game.store, self.game.world_id, self.game.wm,
                             self.game.rules, self.game.player, self.game.tick(),
                             narrator=self.game.narrator, actions=self.game.actions,
                             logger=self.game.logger)

    def chunk(self):
        g = self.game
        c = g.store.get_node(g.world_id, 3, (g.player.x // 16) * 16,
                             (g.player.y // 16) * 16)
        return c or g.store.nodes_of_lod(g.world_id, 3)[0]

    def actions_by(self, name: str):
        g = self.game
        rows = g.store.recent_events(g.world_id, limit=300, by_tick=True)
        return [(e.get("data") or {}).get("action") for e in rows
                if e.get("source") == "engine"
                and (e.get("data") or {}).get("actor") == name]


class TestP0Fixes(P0Base):
    # F-01 ---------------------------------------------------------------
    def test_f01_world_bible_has_magic_and_tech(self):
        g = self.game
        world = g.store.get_world(g.world_id)
        magic = prompts.world_field(world, "magic_system")
        tech = prompts.world_field(world, "tech_baseline")
        self.assertTrue(magic.strip(), "魔法体系不能为空")
        self.assertTrue(tech.strip(), "科技基线不能为空")
        bible = prompts.world_bible(world, g.store.list_nations(g.world_id))
        self.assertIn("魔法体系：" + magic[:80], bible)
        self.assertIn("科技基线：" + tech[:80], bible)
        # data wins over top-level; top-level still accepted for old callers
        self.assertEqual(prompts.world_field(
            {"magic_system": "顶层", "data": {"magic_system": "数据"}}, "magic_system"), "数据")
        self.assertEqual(prompts.world_field(
            {"magic_system": "顶层", "data": {}}, "magic_system"), "顶层")
        # the `world` command prints the same source of truth
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            g.execute("world")
        out = buf.getvalue()
        self.assertIn(magic, out)
        self.assertIn(tech, out)

    # F-02 ---------------------------------------------------------------
    def test_f02_needs_recover_and_nobody_pegs_at_100(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 1, g.player.y + 1
        store.upsert_tile(wid, x, y, "grass", desc="测试草地")
        a = store.add_npc(wid, x, y, "睡者甲", "人类", "测试", hp=10, atk=1, defense=0,
                          state=sim_state_dict(fatigue=94.0, hunger=5.0, morale=50.0))
        b = store.add_npc(wid, x + 1, y, "醒者乙", "人类", "测试", hp=10, atk=1, defense=0,
                          state=sim_state_dict(fatigue=10.0, hunger=5.0, morale=50.0))
        store.commit()
        sim = g.evolution.sim
        sim.step(240, 240, g.player.x, g.player.y)
        na, nb = store.get_npc(a), store.get_npc(b)
        fa = sim_state(na)["fatigue"]
        fb = sim_state(nb)["fatigue"]
        self.assertLess(fa, 100.0, "昏睡后疲劳必须能降下来")
        self.assertLess(fb, 100.0, "疲劳不能无限涨到 100")
        self.assertLessEqual(max(fa, fb), 95.0 + 1e-6, "醒来后不应停在崩溃阈值之上")
        self.assertEqual(sim_state(na).get("condition"), COND_SLEEPING,
                         "甲在 240h 时应正处于睡眠周期")
        self.assertNotEqual(sim_state(nb).get("condition"), COND_SLEEPING,
                            "乙在 240h 时应是清醒的")
        self.assertEqual(na["alive"], 1)
        self.assertEqual(nb["alive"], 1)

    def test_f02_morale_recovers_when_not_stressed(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 1, g.player.y + 1
        nid = store.add_npc(wid, x, y, "安心者", "人类", "测试", hp=10, atk=1, defense=0,
                            state=sim_state_dict(fatigue=5.0, hunger=5.0, morale=50.0))
        store.commit()
        g.evolution.sim.step(12, 12, g.player.x, g.player.y)
        after = sim_state(store.get_npc(nid))["morale"]
        self.assertGreater(after, 50.0, "吃饱睡足时士气应缓慢回升")

    # F-03 ---------------------------------------------------------------
    def test_f03_collapse_once_then_recover(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 1, g.player.y + 1
        nid = store.add_npc(wid, x, y, "昏睡者", "人类", "测试", hp=10, atk=1, defense=0,
                            state=sim_state_dict(fatigue=94.0, hunger=5.0, morale=50.0))
        store.commit()
        sim = g.evolution.sim
        sim.step(4, 4, g.player.x, g.player.y)
        self.assertEqual(self.actions_by("昏睡者").count("collapsed"), 1)
        self.assertEqual(sim_state(store.get_npc(nid)).get("condition"), COND_SLEEPING)
        sim.step(8, 4, g.player.x, g.player.y)
        self.assertEqual(self.actions_by("昏睡者").count("collapsed"), 1,
                         "同一次昏睡不得每个 tick 复发 collapsed")
        self.assertEqual(self.actions_by("昏睡者").count("recovered"), 0)
        sim.step(68, 60, g.player.x, g.player.y)
        acts = self.actions_by("昏睡者")
        self.assertEqual(acts.count("collapsed"), 1)
        self.assertEqual(acts.count("recovered"), 1, "睡够后应醒来一次")
        self.assertNotEqual(sim_state(store.get_npc(nid)).get("condition"), COND_SLEEPING)

    def test_f03_demoralized_episode_resets(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 1, g.player.y + 1
        nid = store.add_npc(wid, x, y, "绝望者", "人类", "测试", hp=10, atk=1, defense=0,
                            state=sim_state_dict(fatigue=90.0, hunger=5.0, morale=10.0))
        store.commit()
        sim = g.evolution.sim
        sim.step(1, 1, g.player.x, g.player.y)
        sim.step(2, 1, g.player.x, g.player.y)
        self.assertEqual(self.actions_by("绝望者").count("demoralized"), 1,
                         "同一轮绝望只警告一次")
        n = store.get_npc(nid)
        st = dict(n["state"])
        st["sim"] = {**sim_state(n), "fatigue": 5.0, "hunger": 5.0, "morale": 50.0}
        store.update_npc(nid, state=st)
        store.commit()
        sim.step(6, 4, g.player.x, g.player.y)   # morale climbs above 30 -> reset
        n = store.get_npc(nid)
        st = dict(n["state"])
        st["sim"] = {**sim_state(n), "fatigue": 90.0, "hunger": 5.0, "morale": 10.0}
        store.update_npc(nid, state=st)
        store.commit()
        sim.step(7, 1, g.player.x, g.player.y)
        self.assertEqual(self.actions_by("绝望者").count("demoralized"), 2,
                         "士气恢复后再次陷入绝望应重新警告")

    # F-04 ---------------------------------------------------------------
    def test_f04_sleeping_npc_cannot_talk(self):
        g = self.game
        store, wid = g.store, g.world_id
        nid = store.add_npc(wid, g.player.x + 1, g.player.y, "睡着的人", "人类", "测试",
                            hp=10, atk=1, defense=0,
                            state=sim_state_dict(condition="sleeping"))
        store.commit()
        ok, reason = can_talk(store, wid, store.get_npc(nid))
        self.assertFalse(ok)
        self.assertEqual(reason, "unconscious")
        # legacy Chinese status still blocked
        nid2 = store.add_npc(wid, g.player.x + 1, g.player.y + 1, "昏迷的人", "人类", "测试",
                             hp=10, atk=1, defense=0, state=sim_state_dict(condition="昏睡"))
        store.commit()
        ok2, _ = can_talk(store, wid, store.get_npc(nid2))
        self.assertFalse(ok2)
        # an ordinary awake NPC is still talkable
        nid3 = store.add_npc(wid, g.player.x, g.player.y + 1, "清醒的人", "人类", "测试",
                             hp=10, atk=1, defense=0, state=sim_state_dict())
        store.commit()
        ok3, _ = can_talk(store, wid, store.get_npc(nid3))
        self.assertTrue(ok3)

    # F-05 ---------------------------------------------------------------
    def test_f05_plants_do_not_rot_food_does(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 1, g.player.y + 1
        pid = store.add_object(wid, x, y, "plant", "野草", "一丛草", tick=0)
        fid = store.add_object(wid, x + 1, y, "food", "干粮", "一块干粮", tick=0)
        store.commit()
        g.evolution.sim._step_objects(100, 100)
        store.commit()
        self.assertEqual(store.get_object(pid)["kind"], "plant", "植物不应腐坏成 rot")
        self.assertEqual(store.get_object(fid)["kind"], "rot", "真正的食物仍应腐坏")

    def test_f05_foraging_keeps_npc_alive_without_food(self):
        g = self.game
        store, wid = g.store, g.world_id
        # find a grass tile with no food/plant objects nearby
        tile = None
        for t in store.list_tiles(wid, g.player.x - 4, g.player.y - 4,
                                  g.player.x + 4, g.player.y + 4):
            if t["terrain"] == "grass" and not store.objects_at(wid, t["x"], t["y"]):
                tile = t
                break
        self.assertIsNotNone(tile)
        nid = store.add_npc(wid, tile["x"], tile["y"], "饥民", "人类", "测试",
                            hp=10, atk=1, defense=0,
                            state=sim_state_dict(hunger=80.0, fatigue=5.0, morale=50.0))
        store.commit()
        g.evolution.sim.step(240, 240, g.player.x, g.player.y)
        n = store.get_npc(nid)
        self.assertEqual(n["alive"], 1, "有草有田的世界里不应凭空饿死")
        self.assertNotIn("died", self.actions_by("饥民"))
        evs = [e for e in store.recent_events(wid, limit=200)
               if (e.get("data") or {}).get("action") == "foraged"]
        self.assertTrue(evs, "应留下采集事实")

    def test_f05_legend_is_complete_and_chinese(self):
        legend = render.symbol_legend()
        for kind, label in render.OBJ_LABEL.items():
            self.assertIn(label, legend, f"图例缺少 {kind}={label}")
        self.assertNotIn("rot", legend, "图例不得出现英文 kind")

    # F-06 ---------------------------------------------------------------
    def test_f06_empty_summary_event_line_omitted(self):
        g = self.game
        store, wid = g.store, g.world_id
        # pick a materialised tile with no events at that exact coordinate
        tile = None
        for t in store.list_tiles(wid, g.player.x - 5, g.player.y - 5,
                                  g.player.x + 5, g.player.y + 5):
            if not store.events_for_player(wid, t["x"], t["y"], 0, limit=5):
                tile = t
                break
        self.assertIsNotNone(tile)
        store.add_event(wid, 3, 3, None, tile["x"], tile["y"], "sim", "",
                        {"action": "collapsed", "actor": "某人", "cause": "fatigue"},
                        source="engine")
        store.commit()
        out = render.render_tile_info(g.wm, tile["x"], tile["y"], describe=False)
        self.assertNotIn("此处发生过", out, "没有文字摘要时不应显示空的事件行")
        self.assertNotIn("；\n", out)

    # F-07 ---------------------------------------------------------------
    def test_f07_set_tile_clears_stale_detail(self):
        g = self.game
        store, wid = g.store, g.world_id
        x, y = g.player.x + 2, g.player.y + 2
        store.upsert_tile(wid, x, y, "grass", desc="一片杂草", data={"detail": "旧草丛文字"},
                          tick=0)
        store.commit()
        lines = apply_program(self.ctx(), {"effects": [{
            "op": "set_tile", "x": x, "y": y, "terrain": "cave",
            "name": "竖井口", "desc": "你亲手挖出的竖井。"}]})
        tile = store.get_tile(wid, x, y)
        self.assertEqual(tile["terrain"], "cave", lines)
        self.assertEqual(tile["desc"], "你亲手挖出的竖井。")
        self.assertFalse((tile.get("data") or {}).get("detail"),
                         "改写地形后旧 detail 必须被清掉")
        info = render.render_tile_info(g.wm, x, y, describe=False)
        self.assertNotIn("旧草丛文字", info)
        self.assertIn("你亲手挖出的竖井", info)

    # F-08 ---------------------------------------------------------------
    def test_f08_journal_orders_by_tick(self):
        g = self.game
        store, wid = g.store, g.world_id
        for tick, mark in ((30, "标记丙"), (10, "标记甲"), (20, "标记乙")):
            store.add_event(wid, tick, 3, None, 0, 0, "llm", mark, {"action": mark},
                            source="llm")
        store.commit()
        recent = store.recent_events(wid, limit=3, by_tick=True)
        self.assertEqual([e["tick"] for e in recent], [30, 20, 10])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            g._show_journal(20)
        out = buf.getvalue()
        self.assertLess(out.index("标记甲"), out.index("标记乙"))
        self.assertLess(out.index("标记乙"), out.index("标记丙"))

    # F-09 ---------------------------------------------------------------
    def test_f09_multiple_code_patches_coexist(self):
        g = self.game
        rules, store, wid = g.rules, g.store, g.world_id
        ok1, m1 = rules.add_code_patch(
            'api["set_rule"]("npc_speech_max_chars", 12, "first")', "first")
        ok2, m2 = rules.add_code_patch(
            'api["set_rule"]("move_cost_hours", 3, "second")', "second")
        self.assertTrue(ok1, m1)
        self.assertTrue(ok2, m2)
        rows = [r for r in store.list_patches(wid, enabled_only=False) if r["kind"] == "code"]
        self.assertEqual(len(rows), 2, "两条 code patch 必须各占一个槽位")
        self.assertNotEqual(rows[0]["target"], rows[1]["target"])
        self.assertTrue(rows[0]["target"].startswith("code:"))
        # reload from disk: both patches replay in order
        r2 = RuntimeRules(store, wid)
        r2.bind_api({})
        r2.run_code_patches()
        self.assertEqual(r2.get("npc_speech_max_chars"), 12)
        self.assertEqual(r2.get("move_cost_hours"), 3)

    # F-10 ---------------------------------------------------------------
    def test_f10_destroy_object_reach_and_world(self):
        g = self.game
        store, wid = g.store, g.world_id
        px, py = g.player.x, g.player.y
        far_id = store.add_object(wid, px + 60, py + 60, "rock", "远处巨石", "60格外", solid=1)
        store.commit()
        lines = apply_program(self.ctx(), {"effects": [
            {"op": "destroy_object", "id": far_id, "desc": "远程摧毁"}]})
        self.assertTrue(any("太远" in ln for ln in lines), lines)
        self.assertEqual(store.get_object(far_id)["alive"], 1)

        w2 = store.create_world("异界", 1, "", "", {})
        other_id = store.add_object(w2, px, py, "rock", "异界石", "别处")
        store.commit()
        lines2 = apply_program(self.ctx(), {"effects": [
            {"op": "destroy_object", "id": other_id, "desc": "跨世界摧毁"}]})
        self.assertTrue(any("世界" in ln for ln in lines2), lines2)
        self.assertEqual(store.get_object(other_id)["alive"], 1)

    # F-11 ---------------------------------------------------------------
    def test_f11_evolution_solid_and_materialized_guard(self):
        g = self.game
        store, wid, ev = g.store, g.world_id, g.evolution
        chunk = self.chunk()
        tx, ty = chunk["x"] + 2, chunk["y"] + 2
        ev._apply_change(3, chunk, 5, {"type": "new_object", "x": tx, "y": ty,
                                        "kind": "rock", "name": "演化落石",
                                        "desc": "滚落的大石"})
        store.commit()
        spawned = [o for o in store.objects_at(wid, tx, ty) if o["name"] == "演化落石"]
        self.assertEqual(len(spawned), 1)
        self.assertEqual(spawned[0]["solid"], 1, "演化生成的岩石必须阻挡通行")

        # unmaterialised chunk inside an already-generated zone
        zone = g.wm.ensure_node(2, 110, 110)
        self.assertIsNone(store.get_node(wid, 3, 96, 96),
                          "前置条件：该地块尚未物化")
        ev._apply_change(2, zone, 5, {"type": "new_object", "x": 110, "y": 110,
                                       "kind": "rock", "name": "虚空石", "desc": "虚空"})
        ev._apply_change(2, zone, 5, {"type": "new_npc", "x": 110, "y": 110,
                                       "name": "虚空人", "role": "路人"})
        store.commit()
        self.assertFalse([o for o in store.list_objects(wid, limit=500)
                          if o["name"] == "虚空石"])
        self.assertIsNone(store.find_npc_by_name(wid, "虚空人"))
        fails = " ".join(ev.failures)
        self.assertIn("未生成的地块", fails)
        self.assertTrue(any("未生成的地块" in f for f in g.rules.failures))
        self.assertIn("⚠ 被拒", "\n".join(g.rules.describe()))

    # F-12 ---------------------------------------------------------------
    def test_f12_sandbox_rejects_pow_shift_and_bigint(self):
        for expr in ("2 ** 8", "lambda ctx: 10 ** 9", "1 << 20", "lambda ctx: 9999999"):
            with self.assertRaises(SandboxError, msg=expr):
                compile_hook(expr)
        with self.assertRaises(SandboxError):
            compile_hook("lambda ctx: 1 << 100")
        for src in ("x = 2 ** 8", "x = 1 << 20", "x = 100000000"):
            self.assertIsNotNone(validate_code(src), src)
        fn = compile_hook("lambda ctx: ctx['x'] + 1")
        self.assertEqual(fn({"x": 2}), 3)

    # F-13 ---------------------------------------------------------------
    def test_f13_eat_never_steps_on_solid_or_food(self):
        g = self.game
        store, wid = g.store, g.world_id
        # find a walkable tile with a free passable neighbour to the south
        nx = ny = None
        for t in store.list_tiles(wid, g.player.x - 6, g.player.y - 6,
                                  g.player.x + 6, g.player.y + 6):
            x, y = t["x"], t["y"]
            if (t["terrain"] != "grass" or (x, y) == (g.player.x, g.player.y)
                    or store.objects_at(wid, x, y) or store.npcs_at(wid, x, y)):
                continue
            below = store.get_tile(wid, x, y + 1)
            if (not below or below["terrain"] not in ("grass", "tall_grass", "farm",
                                                      "forest", "swamp")
                    or store.objects_at(wid, x, y + 1) or store.npcs_at(wid, x, y + 1)):
                continue
            if store.get_tile(wid, x + 1, y) is None or store.get_tile(wid, x + 1, y + 1) is None:
                continue
            if store.objects_at(wid, x + 1, y) or store.objects_at(wid, x + 1, y + 1):
                continue
            nx, ny = x, y
            break
        self.assertIsNotNone(nx, "找不到合适的测试草地")
        npc = store.add_npc(wid, nx, ny, "寻食者", "人类", "测试", hp=10, atk=1, defense=0,
                            state=sim_state_dict(hunger=70.0, fatigue=0.0, morale=50.0))
        rock = store.add_object(wid, nx + 1, ny, "rock", "挡路石", "solid", solid=1)
        food = store.add_object(wid, nx + 1, ny + 1, "food", "干粮", "可吃")
        store.commit()
        g.evolution.sim.step(2, 2, g.player.x, g.player.y)
        n2 = store.get_npc(npc)
        pos = (n2["x"], n2["y"])
        self.assertNotEqual(pos, (nx + 1, ny), "不得踏进 solid 格")
        self.assertNotEqual(pos, (nx + 1, ny + 1), "不得站在食物格上进食")
        self.assertEqual(pos, (nx, ny + 1), "应斜向绕一步到相邻格")
        self.assertEqual(store.get_object(food)["alive"], 0, "相邻后应吃掉食物")
        self.assertEqual(store.get_object(rock)["alive"], 1)
        ate = [e for e in store.recent_events(wid, limit=50)
               if (e.get("data") or {}).get("action") == "ate"]
        self.assertEqual(len(ate), 1)
        self.assertEqual((ate[0]["x"], ate[0]["y"]), pos,
                         "事实坐标必须是移动后的位置")

    # F-14 ---------------------------------------------------------------
    def test_f14_events_mentioning_sees_engine_facts(self):
        g = self.game
        store, wid = g.store, g.world_id
        eid = store.add_event(wid, 50, 3, None, 1, 1, "sim", "",
                              {"action": "died", "actor": "饿汉甲", "cause": "starvation"},
                              source="engine")
        store.commit()
        before = store.events_mentioning(wid, "饿汉甲")
        self.assertEqual(len(before), 1, "未叙述的引擎事实也应能被检索")
        store.set_event_summary(eid, "饿汉甲在寒夜里饿死了。")
        store.commit()
        after = store.events_mentioning(wid, "饿汉甲")
        self.assertEqual(len(after), 1, "叙述前后命中数应一致")

    # F-15 ---------------------------------------------------------------
    def test_f15_mood_enum_normalized_and_displayed_in_chinese(self):
        g = self.game
        store, wid = g.store, g.world_id
        self.assertEqual(normalize_mood("警惕"), "wary")
        self.assertEqual(normalize_mood("glad"), "glad")
        self.assertIsNone(normalize_mood("wary_exhausted"))
        self.assertIsNone(normalize_mood("若有所思"))
        self.assertEqual(mood_label("glad"), "喜悦")
        self.assertEqual(mood_label("喜悦"), "喜悦")
        nid = store.add_npc(wid, g.player.x + 1, g.player.y, "试心者", "人类", "测试",
                            hp=10, atk=1, defense=0)
        store.commit()
        chunk = self.chunk()
        g.evolution._apply_change(3, chunk, 3, {"type": "npc", "name": "试心者",
                                                 "mood": "wary_exhausted"})
        store.commit()
        self.assertEqual(store.get_npc(nid)["mood"], "平静")
        self.assertTrue(any("心情" in f for f in g.evolution.failures))
        g.evolution._apply_change(3, chunk, 3, {"type": "npc", "name": "试心者",
                                                 "mood": "愤怒"})
        store.commit()
        self.assertEqual(store.get_npc(nid)["mood"], "angry")
        info = render.render_tile_info(g.wm, g.player.x + 1, g.player.y, describe=False)
        self.assertIn("愤怒", info)
        self.assertNotIn("angry", info)
        # dialogue mood from the model is canonicalised at the storage boundary
        res = g.narrator.talk(g.player, store.get_npc(nid), "你好")
        self.assertEqual(res["mood"], "wary")
        self.assertEqual(store.get_npc(nid)["mood"], "wary")

    def test_f15_narrator_facts_are_chinese_and_retries_on_english(self):
        g = self.game
        store, wid = g.store, g.world_id
        fact = prompts.fact_to_chinese(
            {"tick": 30, "data": {"action": "collapsed", "actor": "甲", "cause": "fatigue"}})
        self.assertIn("第2天06时", fact)
        self.assertIn("力竭昏倒", fact)
        self.assertNotIn("collapse", fact)
        self.assertNotIn("fatigue", fact)
        # drain existing pending events with the mock first
        g.narrator.narrate_pending(limit=40)
        eid = store.add_event(wid, 40, 3, None, 0, 0, "sim", "",
                              {"action": "collapsed", "actor": "甲", "cause": "fatigue"},
                              source="engine")
        store.commit()
        calls = []

        class StubLLM:
            def json(self, msgs, task="", **kw):
                calls.append(task)
                if task == "narrate":
                    return {"lines": [{"i": 0, "text": "collapse 于 fatigue 附近"}]}
                return {"lines": [{"i": 0, "text": "甲在田埂边力竭昏倒，睡了过去。"}]}

        orig = g.narrator.llm
        g.narrator.llm = StubLLM()
        try:
            g.narrator.narrate_pending(limit=10)
        finally:
            g.narrator.llm = orig
        self.assertEqual(calls, ["narrate", "narrate_zh"])
        row = store.get_event(eid)
        self.assertEqual(row["summary"], "甲在田埂边力竭昏倒，睡了过去。")
        self.assertNotIn("collapse", row["summary"])

    # F-16 ---------------------------------------------------------------
    def test_f16_chunk_name_comes_from_model(self):
        g = self.game
        wm = g.wm
        parent = wm.ensure_node(2, g.player.x, g.player.y)

        class FakeLLM:
            def __init__(self, payload):
                self.payload = payload

            def json(self, msgs, **kw):
                return dict(self.payload)

        orig = wm.llm
        try:
            wm.llm = FakeLLM({
                "name": "落雁渡",
                "summary": "渡口",
                "weather": "晴",
                "patches": [{"terrain": "grass", "x": 0, "y": 0, "w": 16, "h": 16}],
            })
            name, summary, _norm = wm._gen_chunk(parent, 4, 5, 16)
            self.assertEqual(name, "落雁渡")
            # fallback only when the model gives nothing usable
            wm.llm = FakeLLM({"summary": "无名的地块",
                              "patches": [{"terrain": "grass", "x": 0, "y": 0,
                                           "w": 16, "h": 16}]})
            name2, _s2, _n2 = wm._gen_chunk(parent, 4, 5, 16)
            self.assertEqual(name2, "地块 4,5")
            wm.llm = FakeLLM({"name": "地块 4,5", "summary": "x",
                              "patches": [{"terrain": "grass", "x": 0, "y": 0,
                                           "w": 16, "h": 16}]})
            name3, _s3, _n3 = wm._gen_chunk(parent, 4, 5, 16)
            self.assertEqual(name3, "地块 4,5")
        finally:
            wm.llm = orig
        # prompt asks for a model-authored place name
        self.assertIn('"name"', prompts.chunk_task(1, parent, 4, 5, 16))

    # F-17 ---------------------------------------------------------------
    def test_f17_schedule_cache_key_and_config_consistency(self):
        expected = {"chunk": 6, "zone": 48, "region": 168, "world": 720}
        self.assertEqual(DEFAULTS["evolution"]["schedule"], expected)
        with open(os.path.join(ROOT, "configs", "default.json"), encoding="utf-8") as fh:
            cfg_json = json.load(fh)
        self.assertEqual(cfg_json["evolution"]["schedule"], expected)
        with open(os.path.join(ROOT, "docs", "DESIGN.md"), encoding="utf-8") as fh:
            design = fh.read()
        for needle in ("| chunk | 6 游戏小时 |", "| zone | 48 小时 |",
                       "| region | 168 小时 |", "| world | 720 小时 |"):
            self.assertIn(needle, design)
        llm = self.game.llm
        msgs = [{"role": "user", "content": "x"}]
        k_json = llm._key(msgs, "t", 100, 0.5, json_mode=True)
        k_plain = llm._key(msgs, "t", 100, 0.5, json_mode=False)
        k_tools = llm._key(msgs, "t", 100, 0.5, json_mode=True,
                           tools=[{"type": "function", "function": {"name": "set_tile"}}])
        k_tools2 = llm._key(msgs, "t", 100, 0.5, json_mode=True,
                            tools=[{"type": "function", "function": {"name": "create_object"}}])
        self.assertNotEqual(k_json, k_plain, "缓存键必须区分 json_mode")
        self.assertNotEqual(k_json, k_tools, "缓存键必须区分是否带 tools")
        self.assertNotEqual(k_tools, k_tools2, "缓存键必须区分不同 tools schema")
        with open(os.path.join(ROOT, "main.py"), encoding="utf-8") as fh:
            main_src = fh.read()
        self.assertNotIn("未连接到 127.0.0.1:8080", main_src)
        self.assertIn("未连接到 {base_url}", main_src)

    def test_f17_readme_numbers_updated(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
            readme = fh.read()
        self.assertNotIn("~14 tok/s", readme)
        self.assertNotIn("3–4 分钟", readme)
        self.assertNotIn("50 个用例", readme)


if __name__ == "__main__":
    unittest.main()
