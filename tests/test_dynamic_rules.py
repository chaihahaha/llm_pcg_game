"""Tests for model-authored event-driven simulation rules (define_rule).

These cover the sandbox contract, persistence/reload, per-event dispatch,
ToolBox conversion, and the game trigger sites (move / tick / talk / action).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pcg import entities  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.rules import (MAX_SIM_RULES, SIM_TRIGGERS, RuntimeRules)  # noqa: E402
from pcg.sim import mood_label  # noqa: E402
from pcg.toolbox import tools_for_task  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GOLD_STEP = (
    'def rule(ctx):\n'
    '    return [{"op": "grant", "item": "金币", "qty": 1}]\n'
)
TICK_GOLD = (
    'def rule(ctx):\n'
    '    return [{"op": "grant", "item": "金币", "qty": 2}]\n'
)
ACTION_GOLD = (
    'def rule(ctx):\n'
    '    return [{"op": "grant", "item": "金币", "qty": 3}]\n'
)
TALK_RULE = (
    'def rule(ctx):\n'
    '    n = ctx["npc"]\n'
    '    p = ctx["player"]\n'
    '    return [\n'
    '        {"op": "set_npc", "name": n["name"], "mood": "喜悦", '
    '"status": "心情愉快", "note": "被话语打动"},\n'
    '        {"op": "relation", "a_kind": "npc", "a_name": n["name"], '
    '"b_kind": "player", "b_name": p["name"], "kind": "盟友", '
    '"value": 5, "note": "被话语打动"},\n'
    '    ]\n'
)


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


def make_game(tag: str = "dyn", seed: int = 53) -> Game:
    cfg = load_config(None, {
        "llm": {"mock": True, "cache": False, "native_tools": True,
                "cache_path": fresh(f"test_{tag}_cache.db")},
        "game": {"db_path": fresh(f"test_{tag}.db")},
        "evolution": {"enabled": False},
    })
    g = Game(cfg)
    g.auto_story = False
    g.new_world(seed=seed)
    return g


def run_captured(fn) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()


class DynamicRuleBase(unittest.TestCase):
    tag = "dyn"

    def setUp(self):
        self.game = make_game(self.tag)

    def tearDown(self):
        self.game.close()

    def free_neighbor(self, need_npc_slot: bool = False):
        g = self.game
        for d, (dx, dy) in (("w", (0, -1)), ("a", (-1, 0)), ("s", (0, 1)), ("d", (1, 0))):
            nx, ny = g.player.x + dx, g.player.y + dy
            ok, _ = entities.can_enter(g.store, g.world_id, nx, ny, g.rules)
            if not ok:
                continue
            if need_npc_slot and g.store.npcs_at(g.world_id, nx, ny):
                continue
            return d, nx, ny
        self.fail("player has no passable neighbour to test with")


class TestSimRuleSandboxAndStore(DynamicRuleBase):
    tag = "dyn_unit"

    def test_action_tools_expose_dynamic_rule_schema(self):
        tools = {t["function"]["name"]: t["function"]["parameters"]
                 for t in tools_for_task("action")}
        self.assertIn("define_rule", tools)
        self.assertIn("remove_rule", tools)
        props = tools["define_rule"]["properties"]
        self.assertEqual(set(props["trigger"]["enum"]), set(SIM_TRIGGERS))
        self.assertIn("code", props)
        self.assertEqual(set(tools["define_rule"]["required"]),
                         {"name", "trigger", "description", "code"})
        self.assertEqual(set(tools["remove_rule"]["required"]), {"name"})

    def test_sandbox_validation_accepts_valid_rule_and_rejects_bad_code(self):
        ok, err = RuntimeRules.validate_sim_rule("move", GOLD_STEP)
        self.assertTrue(ok, err)
        ok, err = RuntimeRules.validate_sim_rule("tick", TALK_RULE)
        self.assertTrue(ok, err)
        bad_cases = [
            ("jump", GOLD_STEP),
            ("move", ""),
            ("move", "import os\n"),
            ("move", "while True:\n    pass\n"),
            ("move", "def helper(ctx):\n    return []\n"),
            ("move", "def rule():\n    return []\n"),
            ("move", "def rule(ctx):\n    out = []\n    out.append(1)\n    return out\n"),
        ]
        for trigger, src in bad_cases:
            ok, err = RuntimeRules.validate_sim_rule(trigger, src)
            self.assertFalse(ok, f"should reject {trigger}: {src!r}")
            self.assertTrue(err, "rejection must explain why")

    def test_add_persist_reload_overwrite_remove_and_digest(self):
        g = self.game
        ok, msg = g.rules.add_sim_rule(
            "步步生金", "move", GOLD_STEP, description="每走一步获得1枚金币",
            reason="玩家许愿", tick=g.tick())
        self.assertTrue(ok, msg)
        self.assertIn("已生效", msg)
        self.assertIn("步步生金", g.rules.rules_digest())
        self.assertIn("每走一步获得1枚金币", g.rules.rules_digest())
        desc = "\n".join(g.rules.describe())
        self.assertIn("步步生金", desc)
        self.assertIn("def rule(ctx)", desc)
        self.assertEqual(g.rules.list_sim_rules()[0]["trigger"], "move")

        reloaded = RuntimeRules(g.store, g.world_id)
        self.assertTrue(reloaded.has_sim_rule("步步生金"))
        spec = reloaded.sim_rules["步步生金"]
        self.assertEqual(spec["trigger"], "move")
        self.assertEqual(spec["description"], "每走一步获得1枚金币")
        res = reloaded.run_sim_rules("move", {"event": "move", "player": {"gold": 0}})
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["effects"][0]["op"], "grant")
        self.assertEqual(res[0]["effects"][0]["item"], "金币")

        ok, msg = g.rules.add_sim_rule(
            "步步生金", "tick", TICK_GOLD, description="改为每小时获得2枚金币",
            reason="玩家改主意", tick=g.tick())
        self.assertTrue(ok, msg)
        self.assertEqual(len(g.rules.sim_rules), 1)
        self.assertEqual(g.rules.sim_rules["步步生金"]["trigger"], "tick")

        ok, msg = g.rules.remove_sim_rule("步步生金")
        self.assertTrue(ok, msg)
        self.assertIn("已解除", msg)
        self.assertNotIn("步步生金", g.rules.sim_rules)
        self.assertIsNone(g.store.get_patch(g.world_id, "simrule", "步步生金"))
        ok, msg = g.rules.remove_sim_rule("步步生金")
        self.assertFalse(ok)
        self.assertIn("没有名为", msg)

    def test_rule_limit_and_overwrite_at_limit(self):
        g = self.game
        for i in range(MAX_SIM_RULES):
            ok, msg = g.rules.add_sim_rule(f"规则{i}", "tick", "def rule(ctx):\n    return []\n",
                                           description="空规则", reason="占位")
            self.assertTrue(ok, msg)
        ok, msg = g.rules.add_sim_rule("多出来的", "tick", "def rule(ctx):\n    return []\n",
                                       description="超出上限", reason="占位")
        self.assertFalse(ok)
        self.assertIn("上限", msg)
        ok, msg = g.rules.add_sim_rule(f"规则{MAX_SIM_RULES - 1}", "tick",
                                       "def rule(ctx):\n    return []\n",
                                       description="覆盖旧规则", reason="占位")
        self.assertTrue(ok, msg)
        self.assertEqual(len(g.rules.sim_rules), MAX_SIM_RULES)

    def test_broken_rule_row_is_disabled_on_reload(self):
        g = self.game
        g.store.upsert_patch(g.world_id, "simrule", "坏规则",
                             value={"trigger": "move", "description": "损坏规则"},
                             expr="import os\n", reason="测试", source="test", tick=0)
        g.store.commit()
        reloaded = RuntimeRules(g.store, g.world_id)
        self.assertNotIn("坏规则", reloaded.sim_rules)
        self.assertTrue(any("坏规则" in e for e in reloaded.sim_errors))
        row = g.store.get_patch(g.world_id, "simrule", "坏规则")
        self.assertIsNotNone(row)
        self.assertEqual(int(row["enabled"]), 0)

    def test_run_dispatch_cleaning_limits_and_isolation(self):
        g = self.game
        g.rules.add_sim_rule("金币步", "move", GOLD_STEP, description="金币", reason="测试")
        self.assertEqual(g.rules.run_sim_rules("tick", {"player": {}}), [])
        res = g.rules.run_sim_rules("move", {"player": {}})
        self.assertEqual(res[0]["effects"][0]["op"], "grant")

        dirty = (
            'def rule(ctx):\n'
            '    return [\n'
            '        {"op": "rule", "key": "hunger_rate", "value": 0},\n'
            '        {"op": "grant", "item": "金币", "qty": 1},\n'
            '        {"op": "hook", "expr": "lambda c: None"},\n'
            '    ]\n'
        )
        g.rules.add_sim_rule("过滤", "tick", dirty, description="过滤", reason="测试")
        res = g.rules.run_sim_rules("tick", {"player": {}})
        entry = [r for r in res if r["name"] == "过滤"][0]
        self.assertEqual(len(entry["effects"]), 1)
        self.assertEqual(entry["effects"][0]["op"], "grant")
        self.assertIn("忽略了不允许的效果", entry["error"])

        many = (
            'def rule(ctx):\n'
            '    return [{"op": "grant", "item": "金币", "qty": 1} '
            'for i in [1, 2, 3, 4, 5, 6]]\n'
        )
        g.rules.add_sim_rule("限量", "talk", many, description="限量", reason="测试")
        res = g.rules.run_sim_rules("talk", {"player": {}})
        self.assertEqual(len(res[0]["effects"]), 4)

        g.rules.add_sim_rule(
            "改上下文", "action",
            'def rule(ctx):\n'
            '    ctx["player"]["gold"] = 999\n'
            '    return []\n',
            description="测试深拷贝", reason="测试")
        ctx = {"player": {"gold": 5}}
        g.rules.run_sim_rules("action", ctx)
        self.assertEqual(ctx["player"]["gold"], 5)

        for i in range(4):
            g.rules.add_sim_rule(f"限量触发{i}", "action",
                                 "def rule(ctx):\n    return []\n",
                                 description="空", reason="测试")
        res = g.rules.run_sim_rules("action", {"player": {"gold": 5}})
        self.assertEqual(len(res), 5)
        self.assertTrue(any("最多执行 4 条" in str(r.get("error") or "") for r in res))

    def test_rule_exception_disables_only_that_rule(self):
        g = self.game
        g.rules.add_sim_rule(
            "会出错", "move",
            'def rule(ctx):\n'
            '    x = 1 / 0\n'
            '    return []\n',
            description="会出错", reason="测试")
        g.rules.add_sim_rule("正常", "move", GOLD_STEP, description="正常", reason="测试")
        res = g.rules.run_sim_rules("move", {"player": {"gold": 0}})
        self.assertNotIn("会出错", g.rules.sim_rules)
        self.assertTrue(g.rules.has_sim_rule("正常"))
        self.assertTrue(any("会出错" in str(r.get("error") or "") for r in res))
        self.assertTrue(any("会出错" in e for e in g.rules.sim_errors))
        row = g.store.get_patch(g.world_id, "simrule", "会出错")
        self.assertEqual(int(row["enabled"]), 0)


class TestToolBoxDynamicRules(DynamicRuleBase):
    tag = "dyn_tb"

    def test_define_rule_and_remove_rule_tool_conversion(self):
        g = self.game
        resp = {"content": "", "tool_calls": [
            {"id": "d1", "name": "define_rule", "arguments": {
                "name": "步步生金", "trigger": "move",
                "description": "每走一步获得1枚金币", "code": GOLD_STEP,
                "reason": "玩家希望每走一步得到金币"}},
        ]}
        program, errors = g.toolbox.action_to_program(resp, g.player)
        self.assertFalse(errors)
        patch = program["patches"][0]
        self.assertEqual(patch["kind"], "simrule")
        self.assertEqual(patch["name"], "步步生金")
        self.assertEqual(patch["trigger"], "move")
        self.assertEqual(patch["source"], GOLD_STEP.strip())
        self.assertIn("步步生金", program["narrative"])

        apply_out = run_captured(lambda: g._apply_patch(patch, reason="玩家动作：测试"))
        self.assertIn("已生效", apply_out)
        self.assertIn("步步生金", g.rules.sim_rules)

        rm = {"content": "", "tool_calls": [
            {"id": "r1", "name": "remove_rule",
             "arguments": {"name": "步步生金", "reason": "不再需要"}},
        ]}
        program, errors = g.toolbox.action_to_program(rm, g.player)
        self.assertFalse(errors)
        self.assertEqual(program["patches"][0]["kind"], "remove_simrule")
        out = run_captured(lambda: g._apply_patch(program["patches"][0], reason="测试解除"))
        self.assertIn("已解除", out)
        self.assertNotIn("步步生金", g.rules.sim_rules)

    def test_invalid_define_and_unknown_remove_return_feedback(self):
        g = self.game
        cases = [
            ("e1", {"name": "坏代码", "trigger": "move", "description": "坏",
                    "code": "import os\n", "reason": "测试"}, "沙箱"),
            ("e2", {"name": "坏触发", "trigger": "jump", "description": "坏",
                    "code": GOLD_STEP, "reason": "测试"}, "trigger"),
            ("e3", {"name": "", "trigger": "move", "description": "坏",
                    "code": GOLD_STEP, "reason": "测试"}, "name"),
        ]
        for cid, args, needle in cases:
            resp = {"content": "", "tool_calls": [
                {"id": cid, "name": "define_rule", "arguments": args}]}
            program, errors = g.toolbox.action_to_program(resp, g.player)
            self.assertIn(cid, errors)
            self.assertIn(needle, errors[cid])
            self.assertFalse(program.get("patches"))
        rm = {"content": "", "tool_calls": [
            {"id": "rm", "name": "remove_rule",
             "arguments": {"name": "不存在的规则", "reason": "测试"}},
        ]}
        program, errors = g.toolbox.action_to_program(rm, g.player)
        self.assertIn("rm", errors)
        self.assertIn("没有名为", errors["rm"])
        self.assertFalse(program.get("patches"))


class TestGameDynamicRules(DynamicRuleBase):
    tag = "dyn_game"

    def test_rule_context_shape_and_event_extras(self):
        g = self.game
        ctx = g._rule_context("move", from_x=11, from_y=12)
        self.assertEqual(ctx["event"], "move")
        self.assertEqual(ctx["from_x"], 11)
        self.assertEqual(ctx["from_y"], 12)
        self.assertEqual(ctx["day"], g.tick() // 24 + 1)
        self.assertEqual(ctx["hour"], g.tick() % 24)
        for k in ("name", "x", "y", "hp", "hp_max", "level", "gold", "inventory"):
            self.assertIn(k, ctx["player"])
        for k in ("terrain", "name", "desc"):
            self.assertIn(k, ctx["tile"])
        self.assertIsInstance(ctx["near_npcs"], list)
        self.assertIsInstance(ctx["near_objects"], list)

        _, nx, ny = self.free_neighbor(need_npc_slot=True)
        g.store.add_npc(g.world_id, nx, ny, "测试人", role="路人")
        g.store.commit()
        ctx = g._rule_context("tick", hours=3, mode="local")
        self.assertEqual(ctx["hours"], 3)
        self.assertEqual(ctx["mode"], "local")
        self.assertTrue(any(n["name"] == "测试人" and "relation" in n
                            for n in ctx["near_npcs"]))
        ctx = g._rule_context("talk", npc_name="测试人", line="你好", reply="嗯。")
        self.assertEqual(ctx["npc"]["name"], "测试人")
        self.assertEqual(ctx["line"], "你好")
        self.assertEqual(ctx["reply"], "嗯。")
        ctx = g._rule_context("action", intent="翻找")
        self.assertEqual(ctx["intent"], "翻找")

    def test_freeform_define_rule_then_move_triggers_once_and_remove_stops(self):
        g = self.game
        before_gold = int(g.player.data["gold"])
        out = run_captured(lambda: g.execute("do 让每走一步都获得一枚金币"))
        self.assertIn("步步生金", out)
        self.assertIn("已生效", out)
        self.assertIn("步步生金", g.rules.sim_rules)
        self.assertEqual(int(g.player.data["gold"]), before_gold)
        row = g.store.get_patch(g.world_id, "simrule", "步步生金")
        self.assertIsNotNone(row)
        self.assertEqual(int(row["enabled"]), 1)
        self.assertEqual(json.loads(row["value_json"])["trigger"], "move")

        direction, _, _ = self.free_neighbor()
        out = run_captured(lambda: g.execute(f"move {direction}"))
        self.assertIn("规则「步步生金」", out)
        self.assertIn("获得「金币」x1", out)
        self.assertEqual(int(g.player.data["gold"]), before_gold + 1)

        out = run_captured(lambda: g._apply_patch(
            {"kind": "remove_simrule", "name": "步步生金"}, reason="测试解除"))
        self.assertIn("已解除", out)
        self.assertNotIn("步步生金", g.rules.sim_rules)
        self.assertIsNone(g.store.get_patch(g.world_id, "simrule", "步步生金"))
        self.assertEqual(g._fire_dynamic_rules("move", from_x=0, from_y=0), [])
        self.assertEqual(int(g.player.data["gold"]), before_gold + 1)

    def test_tick_rule_fires_when_time_advances(self):
        g = self.game
        ok, msg = g.rules.add_sim_rule(
            "每小时金币", "tick", TICK_GOLD, description="每小时获得2枚金币",
            reason="测试", tick=g.tick())
        self.assertTrue(ok, msg)
        before = int(g.player.data["gold"])
        out = run_captured(lambda: g._report_advance(1, mode="local"))
        self.assertIn("规则「每小时金币」", out)
        self.assertIn("获得「金币」x2", out)
        self.assertEqual(int(g.player.data["gold"]), before + 2)
        self.assertEqual(g.tick(), 1)

    def test_action_rule_fires_after_freeform_action(self):
        g = self.game
        ok, msg = g.rules.add_sim_rule(
            "行动奖励", "action", ACTION_GOLD, description="每次自由动作获得3枚金币",
            reason="测试", tick=g.tick())
        self.assertTrue(ok, msg)
        before = int(g.player.data["gold"])
        out = run_captured(lambda: g.execute("do 翻找四周"))
        self.assertIn("规则「行动奖励」", out)
        self.assertIn("获得「金币」x3", out)
        self.assertEqual(int(g.player.data["gold"]), before + 3)

    def test_talk_rule_sees_npc_and_changes_mood_and_relation(self):
        g = self.game
        _, nx, ny = self.free_neighbor(need_npc_slot=True)
        g.store.add_npc(g.world_id, nx, ny, "测试人", role="路人")
        g.store.commit()
        ok, msg = g.rules.add_sim_rule(
            "对话奖励", "talk", TALK_RULE, description="交谈后对方心情变好、好感+5",
            reason="测试", tick=g.tick())
        self.assertTrue(ok, msg)
        out = run_captured(lambda: g.execute("talk 测试人 你好"))
        self.assertIn("规则「对话奖励」", out)
        npc = g.store.find_npc_by_name(g.world_id, "测试人")
        self.assertEqual(mood_label(npc["mood"]), "喜悦")
        self.assertEqual(npc["status"], "心情愉快")
        rels = [r for r in g.store.relations_for(g.world_id, "npc", "测试人")
                if r.get("other_kind") == "player"]
        self.assertTrue(rels)
        self.assertEqual(int(rels[0]["value"]), 5)
        self.assertEqual(rels[0]["kind"], "盟友")


if __name__ == "__main__":
    unittest.main()
