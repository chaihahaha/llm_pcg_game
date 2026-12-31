"""Acceptance tests for Batch 4 (F-40 .. F-44): native tool calling.

Covers schema generation from authoritative tables, ToolBox conversion and
audit, role=tool rejection feedback retry, old/new path isomorphism on the
mock backend, and the JSON fallback switch.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pcg import prompts  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.rules import DEFAULTS, HOOKS  # noqa: E402
from pcg.sim import MOOD_LABELS  # noqa: E402
from pcg.terrain import KIND_ALIASES, TERRAIN  # noqa: E402
from pcg.toolbox import tools_for_task  # noqa: E402
from pcg.world import LOD_CHUNK  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


def make_game(tag: str = "tc", native: bool = True, seed: int = 31,
              cache: bool = False) -> Game:
    cfg = load_config(None, {
        "llm": {"mock": True, "cache": cache, "native_tools": native,
                "cache_path": fresh(f"test_{tag}_cache.db")},
        "game": {"db_path": fresh(f"test_{tag}.db")},
        "evolution": {"enabled": False},
    })
    g = Game(cfg)
    g.auto_story = False
    g.new_world(seed=seed)
    return g


class ToolCallingBase(unittest.TestCase):
    def setUp(self):
        self.game = make_game("tc")

    def tearDown(self):
        self.game.close()

    def chunk(self):
        g = self.game
        return (g.store.get_node(g.world_id, LOD_CHUNK,
                                 (g.player.x // 16) * 16, (g.player.y // 16) * 16)
                or g.store.nodes_of_lod(g.world_id, LOD_CHUNK)[0])

    def run_line(self, line: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.game.execute(line)
        return buf.getvalue()


class TestSchemaAndTransport(ToolCallingBase):
    def test_schema_is_derived_from_authoritative_tables(self):
        action = {t["function"]["name"]: t["function"]["parameters"]["properties"]
                  for t in tools_for_task("action")}
        self.assertEqual(set(action["set_tile"]["terrain"]["enum"]), set(TERRAIN))
        self.assertEqual(set(action["create_object"]["kind"]["enum"]),
                         set(KIND_ALIASES.keys()) | {"object"})
        self.assertEqual(set(action["apply_rule"]["key"]["enum"]), set(DEFAULTS))
        self.assertIn("hunger_rate", action["apply_rule"]["key"]["enum"])
        self.assertIn("world_misc", action)
        self.assertIn("set_cost_hours", action)
        self.assertEqual(set(action["set_npc"]["mood"]["enum"]), set(MOOD_LABELS.values()))

        evolve = {t["function"]["name"]: t["function"]["parameters"]["properties"]
                  for t in tools_for_task("evolve_chunk")}
        change_props = evolve["apply_changes"]["changes"]["items"]["properties"]
        self.assertEqual(set(change_props["hook"]["enum"]), set(HOOKS))
        self.assertEqual(set(change_props["terrain"]["enum"]), set(TERRAIN))
        self.assertIn("report_evolution", evolve)

        dialogue = {t["function"]["name"]: t["function"]["parameters"]["properties"]
                    for t in tools_for_task("dialogue")}
        self.assertIn("npc_reaction", dialogue)
        self.assertIn("remember", dialogue)
        self.assertIn("update_relation", dialogue)
        self.assertIn("update_quest", dialogue)

        narrate = tools_for_task("narrate")
        self.assertEqual(narrate[0]["function"]["name"], "narrate_fact")
        story = tools_for_task("story")
        self.assertEqual(story[0]["function"]["name"], "propose_quest")
        self.assertIn("refs", story[0]["function"]["parameters"]["properties"])
        self.assertIn("ensure_entity", story[0]["function"]["parameters"]["properties"])

    def test_chat_tools_cache_and_native_tools_off(self):
        g = make_game("tcc", cache=True)
        try:
            msgs = prompts.build("", prompts.action_task(
                1, "搜寻", "玩家", "现场", "空", "世界", "无", "无",
                prompts.EFFECT_OPS_DOC, prompts.RULE_DOC, "", 24))
            tools = tools_for_task("action")
            r1 = g.llm.chat_tools(msgs, tools, task="action")
            self.assertTrue(r1["tool_calls"])
            self.assertEqual(g.llm.stats["tool_calls"], len(r1["tool_calls"]))
            r2 = g.llm.chat_tools(msgs, tools, task="action")
            self.assertEqual(r2["tool_calls"], r1["tool_calls"])
            self.assertEqual(g.llm.stats["cache_hits"], 1)
            # tool_choice participates in the cache key
            k_auto = g.llm._key(msgs, "action", 100, 0.5, tools=tools, tool_choice="auto")
            k_none = g.llm._key(msgs, "action", 100, 0.5, tools=tools, tool_choice="none")
            self.assertNotEqual(k_auto, k_none)
        finally:
            g.close()

        cfg = load_config(None, {
            "llm": {"mock": True, "cache": False, "native_tools": False,
                    "cache_path": fresh("test_tco_cache.db")},
            "game": {"db_path": fresh("test_tco.db")},
            "evolution": {"enabled": False},
        })
        g2 = Game(cfg)
        try:
            from pcg.llm import ToolsUnsupported
            with self.assertRaises(ToolsUnsupported):
                g2.llm.chat_tools([{"role": "user", "content": "x"}],
                                  tools_for_task("action"))
        finally:
            g2.close()


class TestActionTools(ToolCallingBase):
    def test_action_tools_produce_effects_and_learn_action(self):
        g = self.game
        program = g.actions.resolve(g.player, "在脚下挖一口竖井")
        self.assertTrue(program["feasible"])
        self.assertIn("竖井", program["narrative"])
        self.assertEqual([e["op"] for e in program["effects"]],
                         ["set_tile", "create_object", "event"])
        self.assertEqual(program["cost_hours"], 2)
        self.assertEqual(g.actions.program_cost(program), 2)
        self.assertEqual((program.get("new_action") or {}).get("name"), "dig")
        audit = g.toolbox.audit_snapshot(10)
        self.assertTrue(any(a["tool"] == "set_tile" and a["status"] == "ok" for a in audit))
        self.assertTrue(any(a["tool"] == "register_action" and a["status"] == "ok" for a in audit))

    def test_rule_patch_via_tools_and_cost_override(self):
        g = self.game
        program = g.actions.resolve(g.player, "让所有人不必再进食")
        self.assertEqual(program["cost_hours"], 0)
        self.assertEqual(g.actions.program_cost(program), 0)
        self.assertEqual(len(program["patches"]), 1)
        patch = program["patches"][0]
        self.assertEqual((patch["kind"], patch["key"], patch["value"]),
                         ("rule", "hunger_rate", 0))
        out = self.run_line("do 让所有人不必再进食")
        self.assertEqual(g.rules.get("hunger_rate"), 0)
        self.assertIn("hunger_rate", out)

    def test_code_patch_via_tools_applies(self):
        g = self.game
        out = self.run_line("do 念咒让所有人不能再说话")
        self.assertEqual(g.rules.get("npc_speech_max_chars"), 12)
        self.assertIn("代码补丁", out)

    def test_invalid_tool_call_is_rejected_and_fed_back_as_role_tool(self):
        g = self.game
        bad = {"content": "你念出咒语。", "tool_calls": [
            {"id": "c_bad", "name": "apply_rule",
             "arguments": {"key": "hunger_rate", "value": "很饿", "reason": "测试"}}]}
        good = {"content": "你念出咒语。", "tool_calls": [
            {"id": "c_ok1", "name": "world_misc",
             "arguments": {"op": "event", "kind": "magic", "text": "饥饿被取消。"}},
            {"id": "c_ok2", "name": "apply_rule",
             "arguments": {"key": "hunger_rate", "value": "0", "reason": "测试"}},
            {"id": "c_ok3", "name": "set_cost_hours", "arguments": {"cost_hours": 0}}]}
        calls = []

        def fake_chat_tools(msgs, tools, **kw):
            calls.append(list(msgs))
            return bad if len(calls) == 1 else good

        with mock.patch.object(g.llm, "chat_tools", side_effect=fake_chat_tools):
            program = g.actions.resolve(g.player, "施法取消饥饿")
        self.assertEqual(len(calls), 2)
        tool_msgs = [m for m in calls[1] if m.get("role") == "tool"]
        self.assertTrue(any("被拒绝" in m["content"] for m in tool_msgs))
        self.assertEqual(calls[1][-1]["role"], "user")
        self.assertEqual(len(program["patches"]), 1)
        self.assertEqual(program["patches"][0]["value"], 0)
        audit = g.toolbox.audit_snapshot(10)
        self.assertTrue(any(a["tool"] == "apply_rule" and a["status"] == "rejected"
                            for a in audit))
        self.assertTrue(any(a["tool"] == "apply_rule" and a["status"] == "ok"
                            for a in audit))

    def test_register_action_without_effects_is_rejected(self):
        g = self.game
        tb = g.toolbox
        resp = {"content": "", "tool_calls": [
            {"id": "r1", "name": "register_action",
             "arguments": {"name": "wave", "title": "挥手"}}]}
        program, errors = tb.action_to_program(resp, g.player)
        self.assertIn("r1", errors)
        self.assertNotIn("new_action", program)
        self.assertEqual(program["effects"], [])


class TestEvolutionTools(ToolCallingBase):
    def test_evolve_tools_report_and_apply_changes(self):
        g = self.game
        node = self.chunk()
        created = g.evolution.evolve_scope(3, node, 12, g.player.x, g.player.y,
                                           elapsed_hours=6)
        after = g.store.get_node(g.world_id, LOD_CHUNK, node["x"], node["y"])
        self.assertEqual(after["summary"], "疏林边缘出现新的兽径，遗留下被翻动的土。")
        self.assertEqual(after["data"].get("weather"), "起风")
        self.assertTrue(created)
        self.assertEqual(created[0]["summary"], "一头野猪在草甸上翻掘根部，留下泥坑。")
        objs = g.store.objects_at(g.world_id, node["x"] + 8, node["y"] + 8)
        self.assertTrue(any(o["name"] == "兽径泥坑" for o in objs))
        audit = g.toolbox.audit_snapshot(10)
        self.assertTrue(any(a["tool"] == "report_evolution" for a in audit))
        self.assertTrue(any(a["tool"] == "apply_changes" and a["status"] == "ok"
                            for a in audit))

    def test_evolve_rule_patch_value_is_coerced_and_validated(self):
        g = self.game
        node = self.chunk()
        data, errors = g.toolbox.evolve_to_data({"tool_calls": [
            {"id": "r1", "name": "report_evolution",
             "arguments": {"summary": "规则被改写"}},
            {"id": "p1", "name": "apply_changes", "arguments": {
                "changes": [{"type": "patch", "patch_kind": "rule",
                             "key": "hunger_rate", "value": "0", "reason": "神谕"}]}}]})
        self.assertEqual(errors, {})
        self.assertEqual(data["changes"][0]["value"], 0)
        g.evolution._apply(3, node, 12, data)
        self.assertEqual(g.rules.get("hunger_rate"), 0)

    def test_unknown_evolve_tool_is_audited_rejected(self):
        g = self.game
        data, errors = g.toolbox.evolve_to_data({"tool_calls": [
            {"id": "x", "name": "delete_world", "arguments": {}}]})
        self.assertIn("x", errors)
        self.assertEqual(data, {})
        self.assertTrue(any(a["status"] == "rejected" for a in g.toolbox.audit_snapshot(5)))


class TestDialogueStoryNarrateTools(ToolCallingBase):
    def test_dialogue_tools_update_mood_memory_and_relation(self):
        g = self.game
        npc = g.store.list_npcs(g.world_id)[0]
        res = g.narrator.talk(g.player, npc, "你好")
        self.assertIn("塔顶", res["reply"])
        self.assertEqual(res["mood"], "wary")
        self.assertEqual(res["action"], "none")
        mems = g.store.npc_memories(npc["id"])
        self.assertTrue(any("塔顶有光" in m["text"] for m in mems))
        rels = g.store.list_relations(g.world_id, name=npc["name"])
        self.assertTrue(any(r["kind"] == "相识" for r in rels))
        tools = [a["tool"] for a in g.toolbox.audit_snapshot(10)]
        self.assertIn("npc_reaction", tools)
        self.assertIn("remember", tools)
        self.assertIn("update_relation", tools)

    def test_dialogue_update_quest_tool(self):
        g = self.game
        data, errors = g.toolbox.dialogue_to_data({"content": "跟我去看塔。", "tool_calls": [
            {"id": "q1", "name": "update_quest",
             "arguments": {"title": "寻找塔光", "summary": "去守望塔看看"}}]})
        self.assertEqual(errors, {})
        self.assertEqual(data["action"], "quest")
        self.assertEqual(data["action_data"]["quest_title"], "寻找塔光")

    def test_narrate_fact_id_validation(self):
        g = self.game
        ev = g.store.add_event(g.world_id, 6, 3, None, g.player.x, g.player.y,
                               "sim", "",
                               {"action": "died", "actor": "某乙", "cause": "starvation"},
                               source="engine")
        g.store.commit()
        lines, errors = g.toolbox.narrate_to_lines({"tool_calls": [
            {"id": "bad", "name": "narrate_fact",
             "arguments": {"fact_id": 999999, "text": "凭空编造。"}},
            {"id": "good", "name": "narrate_fact",
             "arguments": {"fact_id": ev, "text": "某乙在夜里饿死了。"}}]}, [ev])
        self.assertEqual(lines, [{"i": ev, "text": "某乙在夜里饿死了。"}])
        self.assertIn("bad", errors)
        self.assertFalse(any(a["status"] == "ok" and "编造" in a["detail"]
                             for a in g.toolbox.audit_snapshot(5)))

        # end-to-end: our engine event gets narrated through narrate_fact
        g.narrator.narrate_pending(limit=100)
        row = g.store.conn.execute("SELECT summary FROM events WHERE id=?", (ev,)).fetchone()
        self.assertTrue(row["summary"])
        self.assertNotIn("编造", row["summary"])
        self.assertTrue(any(a["task"] == "narrate" and a["tool"] == "narrate_fact"
                            for a in g.toolbox.audit))

    def test_story_propose_quest_validation_and_materialization(self):
        g = self.game
        npc = g.store.list_npcs(g.world_id)[0]
        px, py = g.player.x, g.player.y
        seen = []
        responses = [
            {"content": "", "tool_calls": [
                {"id": "s1", "name": "propose_quest", "arguments": {
                    "title": "雾中任务", "summary": "s", "objective": "o",
                    "stakes": "st", "hint": "h",
                    "refs": [{"kind": "npc", "name": "幽灵甲"}], "ensure_entity": []}}]},
            {"content": "", "tool_calls": [
                {"id": "s2", "name": "propose_quest", "arguments": {
                    "title": "真实任务", "summary": "s2", "objective": "o2",
                    "stakes": "st2", "hint": "h2",
                    "refs": [{"kind": "npc", "name": npc["name"]},
                             {"kind": "npc", "name": "传令兵丙"}],
                    "ensure_entity": [{"name": "传令兵丙", "race": "人族",
                                       "role": "信使", "dx": 1, "dy": 0}]}}]},
        ]

        def fake_chat_tools(msgs, tools, **kw):
            seen.append("\n".join(m.get("content", "") for m in msgs if m.get("content")))
            return responses[min(len(seen) - 1, len(responses) - 1)]

        with mock.patch.object(g.llm, "chat_tools", side_effect=fake_chat_tools):
            quest = g.narrator.maybe_new_story(g.player, force=True)
        self.assertEqual(len(seen), 2)
        self.assertIn("幽灵甲", seen[1])
        self.assertIn("上一次输出的问题", seen[1])
        self.assertIsNotNone(quest)
        self.assertEqual(quest["title"], "真实任务")
        self.assertEqual(quest["data"]["refs"],
                         [{"kind": "npc", "name": npc["name"]},
                          {"kind": "npc", "name": "传令兵丙"}])
        created = [n for n in g.store.list_npcs(g.world_id) if n["name"] == "传令兵丙"]
        self.assertEqual(len(created), 1)
        self.assertLessEqual(max(abs(created[0]["x"] - px), abs(created[0]["y"] - py)), 3)
        self.assertFalse(any(n["name"] == "幽灵甲"
                             for n in g.store.list_npcs(g.world_id, alive_only=False)))


class TestPathIsomorphism(unittest.TestCase):
    """F-44: mock JSON output and tool calls must produce the same programs."""

    def setUp(self):
        self.gt = make_game("iso_t", native=True, seed=31)
        self.gj = make_game("iso_j", native=False, seed=31)

    def tearDown(self):
        self.gt.close()
        self.gj.close()

    def _program_shape(self, g, program):
        patches = program.get("patches")
        if not isinstance(patches, list) or not patches:
            single = program.get("patch")
            patches = [single] if isinstance(single, dict) and single else []
        return {
            "feasible": program.get("feasible"),
            "narrative": program.get("narrative"),
            "cost_hours": program.get("cost_hours"),
            "effects": program.get("effects") or [],
            "patches": patches,
            "new_action": {k: (program.get("new_action") or {}).get(k)
                           for k in ("name", "title", "description", "cost_hours")},
        }

    def test_action_programs_are_isomorphic(self):
        for intent in ("在脚下挖一口竖井", "让所有人不必再进食", "念咒让所有人不能再说话"):
            pt = self._program_shape(self.gt, self.gt.actions.resolve(self.gt.player, intent))
            pj = self._program_shape(self.gj, self.gj.actions.resolve(self.gj.player, intent))
            self.assertEqual(pt["feasible"], pj["feasible"])
            self.assertEqual(pt["narrative"], pj["narrative"])
            self.assertEqual(pt["cost_hours"], pj["cost_hours"])
            self.assertEqual(pt["effects"], pj["effects"])
            self.assertEqual(pt["new_action"], pj["new_action"])
            if pj["patches"]:
                # numeric coercion yields 0.0 for float rules; values compare equal
                self.assertEqual(len(pt["patches"]), len(pj["patches"]))
                for a, b in zip(pt["patches"], pj["patches"]):
                    self.assertEqual(a["kind"], b["kind"])
                    for k, v in b.items():
                        self.assertEqual(a[k], v)

    def test_dialogue_and_story_are_isomorphic(self):
        gt, gj = self.gt, self.gj
        nt = gt.store.list_npcs(gt.world_id)[0]
        nj = gj.store.list_npcs(gj.world_id)[0]
        rt = gt.narrator.talk(gt.player, nt, "你好")
        rj = gj.narrator.talk(gj.player, nj, "你好")
        self.assertEqual((rt["reply"], rt["mood"], rt["action"]),
                         (rj["reply"], rj["mood"], rj["action"]))
        self.assertEqual([m["text"] for m in gt.store.npc_memories(nt["id"])],
                         [m["text"] for m in gj.store.npc_memories(nj["id"])])
        qt = gt.narrator.maybe_new_story(gt.player, force=True)
        qj = gj.narrator.maybe_new_story(gj.player, force=True)
        self.assertEqual((qt["title"], qt["summary"]), (qj["title"], qj["summary"]))
        self.assertEqual(qt["data"]["objective"], qj["data"]["objective"])
        self.assertEqual(qt["data"]["refs"], qj["data"]["refs"])

    def test_evolve_and_narrate_are_isomorphic(self):
        gt, gj = self.gt, self.gj

        def node(g):
            return (g.store.get_node(g.world_id, LOD_CHUNK,
                                     (g.player.x // 16) * 16, (g.player.y // 16) * 16)
                    or g.store.nodes_of_lod(g.world_id, LOD_CHUNK)[0])

        ct, cj = node(gt), node(gj)
        et = gt.evolution.evolve_scope(3, ct, 12, gt.player.x, gt.player.y, elapsed_hours=6)
        ej = gj.evolution.evolve_scope(3, cj, 12, gj.player.x, gj.player.y, elapsed_hours=6)
        at = gt.store.get_node(gt.world_id, LOD_CHUNK, ct["x"], ct["y"])
        aj = gj.store.get_node(gj.world_id, LOD_CHUNK, cj["x"], cj["y"])
        self.assertEqual(at["summary"], aj["summary"])
        self.assertEqual(at["data"].get("weather"), aj["data"].get("weather"))
        self.assertEqual([e["summary"] for e in et], [e["summary"] for e in ej])
        self.assertEqual([e["kind"] for e in et], [e["kind"] for e in ej])

        evt = gt.store.add_event(gt.world_id, 12, 3, ct["id"], gt.player.x, gt.player.y,
                                 "sim", "", {"action": "died", "actor": "某甲",
                                             "cause": "starvation"}, source="engine")
        evj = gj.store.add_event(gj.world_id, 12, 3, cj["id"], gj.player.x, gj.player.y,
                                 "sim", "", {"action": "died", "actor": "某甲",
                                             "cause": "starvation"}, source="engine")
        gt.store.commit()
        gj.store.commit()
        gt.narrator.narrate_pending(limit=100)
        gj.narrator.narrate_pending(limit=100)
        st = gt.store.conn.execute("SELECT summary FROM events WHERE id=?",
                                   (evt,)).fetchone()["summary"]
        sj = gj.store.conn.execute("SELECT summary FROM events WHERE id=?",
                                   (evj,)).fetchone()["summary"]
        self.assertTrue(st)
        self.assertEqual(st, sj)


class TestLegacyFallback(ToolCallingBase):
    def test_json_fallback_gets_legacy_hint(self):
        g = self.game
        g.llm.native_tools = False
        seen = []
        orig = g.llm.json

        def spy(msgs, **kw):
            seen.append("\n".join(m["content"] for m in msgs if m["content"]))
            return orig(msgs, **kw)

        with mock.patch.object(g.llm, "json", side_effect=spy):
            prog = g.actions.resolve(g.player, "在脚下挖一口竖井")
        self.assertTrue(prog["feasible"])
        self.assertTrue(any("兼容模式" in s and "feasible" in s for s in seen))


if __name__ == "__main__":
    unittest.main()
