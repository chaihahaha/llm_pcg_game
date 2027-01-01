"""The engine records facts; only the model writes world text.

A player asked whether "you were staring into the abyss" came from the code or
from the model.  It was the model — but auditing the codebase turned up plenty
of authored narrative that *did* come from Python ("only a cold heap of ash
left", "collapsed where it stood").  These tests hold the line:

    engine -> structured facts (no prose)  ->  model -> chronicle text

so nothing in the deterministic substrate can ever author worldbuilding again.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pcg import render  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.game import Game  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "pcg")

# prose that used to be authored by the engine; it must not come back
FORBIDDEN_PROSE = [
    "饥困中倒下", "冷透的灰烬", "腐败变质", "怒火中烧", "扑了上去",
    "信念开始动摇", "的怒气消了", "就地昏睡过去", "被毁后的残迹",
    "玩家击败了", "目睹", "幸灾乐祸",
]


def fresh(name: str) -> str:
    p = os.path.join(ROOT, "data", name)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(p + suf):
            os.remove(p + suf)
    return p


class TestNoAuthoredNarrative(unittest.TestCase):
    def test_engine_modules_contain_no_narrative_prose(self):
        offenders = []
        for fname in ("sim.py", "entities.py", "db.py", "evolution.py", "world.py"):
            src = open(os.path.join(SRC, fname), encoding="utf-8").read()
            for phrase in FORBIDDEN_PROSE:
                if phrase in src:
                    offenders.append(f"{fname}: {phrase}")
        self.assertFalse(offenders, "引擎里又出现了写死的叙述文字：\n  " + "\n  ".join(offenders))

    def test_mood_is_an_enum_not_prose(self):
        from pcg.sim import derive_mood
        mood = derive_mood({"anger": 90, "hunger": 0, "fatigue": 0, "morale": 50}, 10, 10, 0)
        self.assertEqual(mood, "angry")
        self.assertNotRegex(mood, r"[\u4e00-\u9fff]", "情绪不应是写死的中文散文")


class TestFactsThenNarration(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None, {
            "llm": {"mock": True, "cache_path": fresh("test_narr_cache.db")},
            "game": {"db_path": fresh("test_narr.db")},
        })
        self.game = Game(self.cfg)
        self.game.auto_story = False
        self.game.new_world(seed=5)

    def tearDown(self):
        self.game.close()

    def say(self, line: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.game.execute(line)
        return buf.getvalue()

    def test_engine_events_carry_facts_and_no_text(self):
        g = self.game
        engine_events = [e for e in g.store.recent_events(g.world_id, limit=40)
                         if e.get("source") == "engine"]
        self.assertTrue(engine_events, "生成地块本应留下引擎事件")
        for ev in engine_events:
            self.assertEqual(ev["summary"], "", "引擎事件不得自带文字")
            self.assertTrue(ev["data"].get("action"), "引擎事件必须带结构化事实")

    def test_substrate_and_combat_only_emit_facts(self):
        g = self.game
        npc = g.store.npcs_near(g.world_id, g.player.x, g.player.y, 40, limit=1)[0]
        g.store.update_npc(npc["id"], x=g.player.x, y=g.player.y + 1)
        g.store.commit()
        before = {e["id"] for e in g.store.recent_events(g.world_id, limit=200)}
        self.say(f"attack {npc['name']}")
        g.evolution.sim.step(24 * 5, 24 * 5, g.player.x, g.player.y)
        for ev in g.store.recent_events(g.world_id, limit=200):
            if ev["id"] not in before and ev.get("source") == "engine":
                self.assertEqual(ev["summary"], "", ev)

    def test_journal_narrates_pending_facts(self):
        g = self.game
        self.assertTrue(g.store.pending_events(g.world_id), "应有未叙述的引擎事实")
        self.say("journal 10")
        self.assertEqual(g.store.pending_events(g.world_id), [],
                         "journal 应该把结构化事实交给模型写成文字")
        for ev in g.store.recent_events(g.world_id, limit=20):
            self.assertTrue(render.format_event(ev), "每条历史都要能显示")

    def test_unnarrated_event_still_displays_as_data(self):
        g = self.game
        eid = g.store.add_event(g.world_id, 5, 3, None, 1, 1, "death", "",
                                {"action": "died", "actor": "某人", "cause": "starvation"},
                                source="engine")
        ev = g.store.get_event(eid)
        line = render.format_event(ev)
        self.assertIn("死亡", line)
        self.assertIn("饿死", line)
        self.assertNotIn("died", line)
        self.assertNotIn("starvation", line)
        self.assertNotIn("·", line)          # no invented punctuation/flavour
        # raw simulator facts must stay Chinese and hide internal ids
        eid = g.store.add_event(g.world_id, 6, 3, None, 1, 1, "sim", "",
                                {"action": "foraged", "actor": "马二棚", "actor_id": 5,
                                 "terrain": "tall_grass"}, source="engine")
        line = render.format_event(g.store.get_event(eid))
        self.assertIn("采集", line)
        self.assertIn("马二棚", line)
        self.assertNotIn("foraged", line)
        self.assertNotIn("actor_id", line)
        self.assertNotIn("tall_grass", line)

    def test_narration_uses_facts_without_inventing(self):
        """The prompt must hand the model the facts and forbid new events."""
        from pcg import prompts
        text = prompts.narrate_task(1, "world", '0: {"action":"died","actor":"甲"}')
        self.assertIn("action", text)
        self.assertIn("不要新增未给出的事件", text)


if __name__ == "__main__":
    unittest.main()
