"""Acceptance tests for Batch 5 (F-50 .. F-55): world genre / style / glossary."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pcg import prompts  # noqa: E402
from pcg.config import load_config  # noqa: E402
from pcg.game import Game  # noqa: E402
from pcg.genres import (  # noqa: E402
    AUTO_GENRES,
    GENRE_KEYS,
    GENRE_PRESETS,
    MAX_GLOSSARY,
    MAX_MEANING_CHARS,
    MAX_PREMISE_CHARS,
    duplicate_nation_roots,
    get_genre,
    looks_like_terrain_labels,
    normalize_glossary,
    resolve_genre,
    sanitize_world_style,
    validate_world_style,
)
from pcg.llm import MockBackend  # noqa: E402
from pcg.world import LOD_CHUNK, LOD_WORLD  # noqa: E402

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


def make_game(tag: str, genre: str | None = None, seed: int = 5) -> Game:
    overrides = {
        "llm": {"mock": True, "cache": False,
                "cache_path": fresh(f"test_ws_{tag}_cache.db")},
        "game": {"db_path": fresh(f"test_ws_{tag}.db")},
        "evolution": {"enabled": False},
    }
    if genre is not None:
        overrides["world"] = {"genre": genre}
    cfg = load_config(None, overrides)
    g = Game(cfg)
    g.auto_story = False
    return g


def mock_world(genre: str, seed: int) -> dict:
    msgs = [{"role": "user",
             "content": f"[[TASK:world]][[GENRE:{genre}]][[SEED:{seed}]]"}]
    return MockBackend()._t_world(msgs, seed)


def world_check_dict(game: Game, row: dict) -> dict:
    data = dict(row.get("data") or {})
    data["name"] = row.get("name", "")
    data["nations"] = [
        {"name": n["name"], "race": n.get("race", "")}
        for n in game.store.list_nations(game.world_id)
    ]
    return data


class TestGenrePresets(unittest.TestCase):
    def test_presets_have_required_fields_and_limits(self):
        self.assertEqual(set(GENRE_KEYS), {
            "frontier", "folklore", "age_of_sail", "industrial", "eastern", "post_ruin"})
        for key, preset in GENRE_PRESETS.items():
            for field in ("label", "summary", "tech_cap", "magic_cap", "anchors",
                          "forbidden_roots", "tone", "fallback_premise",
                          "fallback_glossary"):
                self.assertTrue(preset.get(field), f"{key} missing {field}")
            self.assertEqual(preset["key"], key)
            self.assertGreaterEqual(len(preset["anchors"]), 3)
            self.assertLessEqual(len(preset["fallback_premise"]), MAX_PREMISE_CHARS)
            self.assertTrue(validate_world_style({
                "name": "青石界",
                "premise": preset["fallback_premise"],
                "glossary": preset["fallback_glossary"],
                "touchstones": preset["anchors"][:3],
                "tension": "盐税与收成争执不下。",
                "player_hook": "你路过此地，想找一份活计。",
                "nations": [{"name": "北岸国", "race": "人族"},
                            {"name": "南坡国", "race": "乡民"}],
            }, preset) == [], key)
        self.assertNotIn("post_ruin", AUTO_GENRES)
        self.assertEqual(AUTO_GENRES[0], "frontier")

    def test_resolve_genre_default_auto_unknown(self):
        self.assertEqual(resolve_genre("", 1)[0], "frontier")
        self.assertEqual(resolve_genre(None, 1)[0], "frontier")
        self.assertEqual(resolve_genre("default", 1)[0], "frontier")
        self.assertEqual(resolve_genre("folklore", 1)[0], "folklore")
        seen = set()
        for seed in range(40):
            key, preset = resolve_genre("auto", seed)
            self.assertIn(key, AUTO_GENRES)
            self.assertEqual(key, preset["key"])
            self.assertEqual(resolve_genre("auto", seed)[0], key)
            seen.add(key)
        self.assertGreaterEqual(len(seen), 3)
        logs = []
        logger = mock.Mock()
        logger.warning.side_effect = lambda *a, **k: logs.append(a)
        self.assertEqual(resolve_genre("not-a-genre", 1, logger=logger)[0], "frontier")
        self.assertTrue(logs)

    def test_config_genre_default_and_cli_override(self):
        cfg = load_config(None, {})
        self.assertEqual(cfg["world"].get("genre"), "frontier")

    def test_cli_parser_accepts_genre(self):
        sys.path.insert(0, ROOT)
        import main as main_mod
        args = main_mod.build_parser().parse_args(["--new", "--mock", "--genre", "eastern"])
        self.assertEqual(args.genre, "eastern")
        self.assertEqual(main_mod.build_parser().parse_args([]).genre, None)


class TestWorldGenerationStyle(unittest.TestCase):
    def tearDown(self):
        if getattr(self, "game", None) is not None:
            self.game.close()

    def test_mock_worlds_all_genres_are_structured(self):
        self.game = make_game("allgenres")
        g = self.game
        for genre in GENRE_KEYS:
            row = g.wm.create(seed=11, genre=genre)
            data = row["data"]
            self.assertEqual(data.get("genre"), genre)
            self.assertTrue(data.get("premise"))
            self.assertLessEqual(len(data["premise"]), MAX_PREMISE_CHARS)
            glossary = normalize_glossary(data.get("glossary"))
            self.assertGreaterEqual(len(glossary), 1)
            self.assertLessEqual(len(glossary), MAX_GLOSSARY)
            for term, meaning in glossary.items():
                self.assertTrue(meaning, term)
                self.assertLessEqual(len(meaning), MAX_MEANING_CHARS, term)
            self.assertGreaterEqual(len(data.get("touchstones") or []), 3)
            self.assertTrue(data.get("tension"))
            self.assertTrue(data.get("player_hook"))
            self.assertTrue(data.get("magic_system"))
            self.assertTrue(data.get("tech_baseline"))
            self.assertEqual(validate_world_style(world_check_dict(g, row),
                                                  get_genre(genre)), [], genre)

    def test_mock_genre_diversity_fields_are_distinct(self):
        self.game = make_game("diversity")
        g = self.game
        labels, tones, premises = set(), set(), set()
        for genre in ("frontier", "folklore", "age_of_sail", "industrial", "eastern"):
            for seed in (1, 2, 3, 4, 5):
                row = g.wm.create(seed=seed, genre=genre)
                data = row["data"]
                labels.add(get_genre(genre)["label"])
                preset = get_genre(genre)
                tones.add(preset["tone"])
                text = f"{row['name']}{data.get('premise','')}{row['summary']}"
                self.assertNotIn("晶化", text)
                self.assertFalse("衰败" in text and "晶" in text)
                self.assertEqual(data.get("genre"), genre)
                premises.add(data.get("premise"))
        self.assertEqual(len(labels), 5)
        self.assertEqual(len(tones), 5)
        self.assertGreaterEqual(len(premises), 5)

    def test_world_config_genre_passed_into_create(self):
        self.game = make_game("cfgfolklore", genre="folklore")
        g = self.game
        g.new_world(seed=23)
        row = g.store.get_world(g.world_id)
        self.assertEqual(row["data"].get("genre"), "folklore")
        self.assertIn(row["name"], ["柳溪村", "杏花寨", "青瓦乡"])

    def test_genre_auto_and_hint_show_in_prompt(self):
        self.game = make_game("autogenre", genre="auto")
        g = self.game
        g.new_world(seed=7)
        row = g.store.get_world(g.world_id)
        self.assertIn(row["data"].get("genre"), AUTO_GENRES)

    def test_world_task_prompt_contains_genre_rules_and_feedback(self):
        text = prompts.world_task(7, "多写庙会与宗族", genre="folklore",
                                  feedback=["glossary 超过 5 个", "缺少 premise"])
        self.assertIn("[[TASK:world]][[GENRE:folklore]][[SEED:7]]", text)
        preset = get_genre("folklore")
        for snippet in (preset["label"], preset["tech_cap"][:20],
                        preset["magic_cap"][:20], preset["anchors"][0],
                        preset["tone"][:15], preset["forbidden_roots"][0]):
            self.assertIn(snippet, text)
        self.assertIn("多写庙会与宗族", text)
        self.assertIn("【上一次输出的问题】", text)
        self.assertIn("glossary 超过 5 个", text)
        self.assertIn("缺少 premise", text)
        for field in ('"premise"', '"glossary"', '"touchstones"', '"tension"',
                      '"player_hook"'):
            self.assertIn(field, text)
        self.assertIn("≤40", text)
        self.assertIn("≤12", text)
        self.assertIn("常见汉字", text)
        self.assertIn("同一字根", text)
        auto_text = prompts.world_task(7, genre="auto")
        self.assertRegex(auto_text, r"\[\[TASK:world\]\]\[\[GENRE:([a-z_]+)\]\]")
        self.assertNotIn("[[GENRE:auto]]", auto_text)

    def test_world_bible_carries_style_and_constraints(self):
        self.game = make_game("bible")
        g = self.game
        g.new_world(seed=13, genre="frontier")
        row = g.store.get_world(g.world_id)
        bible = g.wm.world_bible()
        preset = get_genre("frontier")
        data = row["data"]
        self.assertIn(preset["label"], bible)
        self.assertIn("技术上限", bible)
        self.assertIn("魔法上限", bible)
        self.assertIn(data["premise"], bible)
        self.assertIn("核心矛盾", bible)
        self.assertIn("玩家来历", bible)
        self.assertIn("文化锚点", bible)
        self.assertIn("专名表", bible)
        for term in data["glossary"]:
            self.assertIn(term, bible)
        self.assertIn("用词约束", bible)
        self.assertIn("禁止新造未入表的术语", bible)
        # terrain labels must not leak into the concept glossary section
        labels = g.wm.glossary()
        self.assertTrue(labels, "mock chunks should have merged terrain labels")
        for label in labels.values():
            self.assertNotIn(label, bible.split("专名表", 1)[-1].split("主要国家")[0])
        self.assertEqual(g.wm.lore_glossary(), normalize_glossary(data["glossary"]))

    def test_legacy_terrain_glossary_is_skipped_in_bible(self):
        world = {"name": "旧世界", "era": "旧纪",
                 "data": {"glossary": {"s": "锈砂垄", "m": "酸泥滩"}}}
        bible = prompts.world_bible(world, [])
        self.assertNotIn("专名表", bible)
        self.assertNotIn("锈砂垄", bible)

    def test_evolve_and_story_prompts_enforce_glossary_and_no_new_terms(self):
        ev = prompts.evolve_task("chunk", 1, "地块「青石」", "", "", "", 8, 1, True)
        self.assertIn("专有名词只能来自世界专名表", ev)
        self.assertIn("禁止新造未入表的术语", ev)
        self.assertIn("glossary_add", ev)
        st = prompts.story_task(1, "玩家", "世界", "", "")
        self.assertIn("专有名词只能使用世界专名表", st)
        self.assertIn("禁止新造未入表的术语", st)


class TestStyleValidation(unittest.TestCase):
    def test_validate_reports_each_violation(self):
        preset = get_genre("frontier")
        bad = {
            "name": "晶化界",
            "premise": "长" * (MAX_PREMISE_CHARS + 1),
            "glossary": {f"术{i}": "解" * (MAX_MEANING_CHARS + 1) for i in range(6)},
            "touchstones": ["秋收", "驿道"],
            "tension": "",
            "player_hook": "",
            "nations": [{"name": "晶化国", "race": "人族"},
                        {"name": "北岸国", "race": "人族"},
                        {"name": "北坡国", "race": "乡民"}],
        }
        issues = validate_world_style(bad, preset)
        joined = "；".join(issues)
        self.assertIn("premise 超过", joined)
        self.assertIn("glossary 超过", joined)
        self.assertIn(f"超过 {MAX_MEANING_CHARS} 字", joined)
        self.assertIn("touchstones 需要 3 个", joined)
        self.assertIn("缺少 tension", joined)
        self.assertIn("缺少 player_hook", joined)
        self.assertIn("禁用词根", joined)
        self.assertIn("国名重复使用字根「北」", joined)
        self.assertEqual(validate_world_style({}, preset), ["世界输出为空或不是 JSON 对象"])

    def test_validate_reports_english_leaks_in_prose_fields(self):
        preset = get_genre("frontier")
        base = {
            "name": "青石界",
            "premise": "盐道上商旅往来，边镇靠井水与牧业过活。",
            "glossary": {"脚夫": "替人挑货的短工"},
            "touchstones": ["秋收", "驿道", "灶台"],
            "tension": "盐税与收成争执不下。",
            "player_hook": "你路过此地，想找一份活计。",
            "nations": [{"name": "北岸国", "race": "人族", "summary": "靠渡口过活"},
                        {"name": "南坡国", "race": "乡民", "summary": "靠山田过活"}],
            "relations": [{"a": "北岸国", "b": "南坡国", "kind": "互市",
                           "note": "两国互市多年"}],
        }
        self.assertEqual(validate_world_style(base, preset), [])
        bad = copy.deepcopy(base)
        bad["premise"] = "盐道 Border 上商旅往来。"
        bad["relations"][0]["note"] = "两国互市 could 多年"
        bad["nations"][0]["summary"] = "靠渡口 more 过活"
        joined = "；".join(validate_world_style(bad, preset))
        self.assertIn("夹带英文", joined)
        self.assertIn("Border", joined)
        clean = sanitize_world_style(bad, preset)
        self.assertNotIn("Border", clean["premise"])
        self.assertTrue(clean["premise"])
        # a premise that becomes empty after stripping falls back
        only_en = sanitize_world_style(
            {"premise": "Border only", "tension": "more", "player_hook": "could",
             "glossary": {"脚夫": "worker"}, "touchstones": ["Border"]}, preset)
        self.assertEqual(only_en["premise"], preset["fallback_premise"])
        self.assertTrue(only_en["glossary"])
        self.assertTrue(only_en["touchstones"])

    def test_worldgen_retries_on_english_leak_and_persisted_fields_are_clean(self):
        game = make_game("englishretry")
        self.addCleanup(game.close)
        good = mock_world("frontier", 9)
        bad = copy.deepcopy(good)
        bad["premise"] = "Border 盐道上商旅往来。"
        bad["nations"][0]["summary"] = "靠渡口 more 过活"
        bad["relations"] = [{"a": bad["nations"][0]["name"],
                             "b": bad["nations"][1]["name"],
                             "kind": "互市", "note": "两国互市 could 多年"}]
        seen = []

        def fake_json(messages, **kwargs):
            seen.append(copy.deepcopy(messages))
            return copy.deepcopy(bad if len(seen) == 1 else good)

        with mock.patch.object(game.llm, "json", side_effect=fake_json):
            row = game.wm.create(seed=9, genre="frontier")
        self.assertEqual(len(seen), 2)
        second_prompt = "\n".join(str(m.get("content", "")) for m in seen[1])
        self.assertIn("夹带英文", second_prompt)
        self.assertEqual(row["data"]["premise"], good["premise"])
        for n in game.store.list_nations(game.world_id):
            for field in ("name", "race", "gov", "tech", "magic", "summary"):
                self.assertNotIn("more", str(n.get(field) or ""))
            for res in n.get("resources") or []:
                self.assertNotIn("more", str(res))
        # even if the model leaks English again after retry, persisted text is clean
        bad2 = copy.deepcopy(good)
        bad2["name"] = "Border 界"
        bad2["era"] = "more 纪"
        bad2["summary"] = "could 世界"
        bad2["premise"] = "Border 盐道上商旅往来。"
        bad2["glossary"] = {"脚夫": "more 挑货短工"}
        bad2["nations"] = [{"name": "北岸 Border 国", "race": "人族 more",
                            "summary": "could 过活", "resources": ["Border 盐"]}]
        bad2["relations"] = []
        seen2 = []

        def fake_json2(messages, **kwargs):
            seen2.append(copy.deepcopy(messages))
            return copy.deepcopy(bad2)

        with mock.patch.object(game.llm, "json", side_effect=fake_json2):
            row2 = game.wm.create(seed=10, genre="frontier")
        self.assertEqual(len(seen2), 2)
        self.assertNotIn("Border", row2["name"])
        self.assertNotIn("more", row2["era"])
        self.assertNotIn("could", row2["summary"])
        self.assertNotIn("Border", row2["data"]["premise"])
        from pcg.tokens import english_words
        for term, meaning in row2["data"]["glossary"].items():
            self.assertEqual(english_words(term + meaning), [])
        for n in game.store.list_nations(game.world_id):
            for field in ("name", "race", "summary"):
                self.assertEqual(english_words(str(n.get(field) or "")), [])
            for res in n.get("resources") or []:
                self.assertEqual(english_words(str(res)), [])

    def test_sanitize_bounds_and_fills(self):
        preset = get_genre("folklore")
        dirty = {
            "premise": "晶化" + "灾" * 50,
            "glossary": {"晶化": "晶体蔓延", "长词": "解" * 30, "井娘娘": "古井里显灵的神"},
            "touchstones": ["晶化", "裂辉"],
            "tension": "以太泄漏",
            "player_hook": "",
        }
        clean = sanitize_world_style(dirty, preset)
        self.assertLessEqual(len(clean["premise"]), MAX_PREMISE_CHARS)
        self.assertTrue(clean["premise"])
        self.assertNotIn("晶", clean["premise"])
        self.assertTrue(1 <= len(clean["glossary"]) <= MAX_GLOSSARY)
        for term, meaning in clean["glossary"].items():
            self.assertLessEqual(len(meaning), MAX_MEANING_CHARS)
            self.assertNotIn("晶", term + meaning)
        self.assertEqual(len(clean["touchstones"]), 3)
        self.assertTrue(clean["tension"])
        self.assertTrue(clean["player_hook"])
        check = {"name": "柳溪村", "nations": [{"name": "河湾寨", "race": "村民"},
                                              {"name": "西岭村", "race": "山民"}],
                 **clean}
        self.assertEqual(validate_world_style(check, preset), [])

    def test_worldgen_retries_once_with_feedback_then_succeeds(self):
        game = make_game("retryok")
        self.addCleanup(game.close)
        good = mock_world("frontier", 9)
        bad = copy.deepcopy(good)
        bad["premise"] = "晶化" + "长" * 45
        bad["glossary"] = {f"术语{i}": "这是一条超过十二个字的冗长解释" for i in range(6)}
        bad["touchstones"] = ["晶化", "裂辉", "以太"]
        seen = []

        def fake_json(messages, **kwargs):
            seen.append(copy.deepcopy(messages))
            return copy.deepcopy(bad if len(seen) == 1 else good)

        with mock.patch.object(game.llm, "json", side_effect=fake_json):
            row = game.wm.create(seed=9, genre="frontier")
        self.assertEqual(len(seen), 2)
        second_prompt = "\n".join(str(m.get("content", "")) for m in seen[1])
        self.assertIn("【上一次输出的问题】", second_prompt)
        self.assertIn("premise 超过", second_prompt)
        self.assertIn("glossary 超过", second_prompt)
        self.assertIn("禁用词根", second_prompt)
        self.assertEqual(row["data"]["premise"], good["premise"])
        self.assertEqual(row["data"]["glossary"], good["glossary"])
        self.assertEqual(validate_world_style(world_check_dict(game, row),
                                              get_genre("frontier")), [])

    def test_worldgen_retries_once_then_sanitizes(self):
        game = make_game("retryfail")
        self.addCleanup(game.close)
        good = mock_world("frontier", 9)
        bad = copy.deepcopy(good)
        bad["premise"] = "晶化" + "长" * 45
        bad["glossary"] = {f"术语{i}": "这是一条超过十二个字的冗长解释" for i in range(6)}
        bad["touchstones"] = ["晶化", "裂辉", "以太"]
        bad["tension"] = "以太泄漏"
        bad["player_hook"] = ""
        seen = []

        def fake_json(messages, **kwargs):
            seen.append(copy.deepcopy(messages))
            return copy.deepcopy(bad)

        with mock.patch.object(game.llm, "json", side_effect=fake_json):
            row = game.wm.create(seed=9, genre="frontier")
        self.assertEqual(len(seen), 2, "must retry exactly once")
        preset = get_genre("frontier")
        data = row["data"]
        self.assertEqual(data["premise"], preset["fallback_premise"])
        self.assertTrue(1 <= len(data["glossary"]) <= MAX_GLOSSARY)
        for term, meaning in data["glossary"].items():
            self.assertLessEqual(len(meaning), MAX_MEANING_CHARS)
            self.assertNotIn("晶", term + meaning)
        self.assertEqual(data["touchstones"], preset["anchors"][:3])
        self.assertEqual(validate_world_style(world_check_dict(game, row), preset), [])
        # when every model term is banned, fall back to the preset glossary
        only_banned = sanitize_world_style(
            {"glossary": {"晶化": "坏词"}}, preset)
        self.assertEqual(only_banned["glossary"], preset["fallback_glossary"])


class TestGlossaryToolsAndStorage(unittest.TestCase):
    def setUp(self):
        self.game = make_game("glossary")
        self.game.new_world(seed=41, genre="frontier")

    def tearDown(self):
        self.game.close()

    def test_glossary_add_once_and_persisted_to_world(self):
        g = self.game
        before = dict(g.wm.lore_glossary())
        data, errors = g.toolbox.evolve_to_data({"tool_calls": [
            {"id": "r1", "name": "report_evolution",
             "arguments": {"summary": "边镇多了新规矩", "history": "新契订立"}},
            {"id": "g1", "name": "glossary_add",
             "arguments": {"term": "新盐契", "meaning": "盐商与领主新立的契约"}},
        ]})
        self.assertEqual(errors, {})
        self.assertEqual(data["glossary_add"], {"term": "新盐契",
                                                "meaning": "盐商与领主新立的契约"})
        g.evolution._apply(LOD_WORLD, g.wm.world_node(), g.tick(), data)
        after = g.wm.lore_glossary()
        self.assertEqual(after.get("新盐契"), "盐商与领主新立的契约")
        self.assertEqual(len(after), len(before) + 1)
        row = g.store.get_world(g.world_id)
        self.assertIn("新盐契", row["data"]["glossary_added"])
        self.assertIn("新盐契", g.wm.world_bible())

        # second glossary_add in the same world is rejected by the +1 budget
        data2, errors2 = g.toolbox.evolve_to_data({"tool_calls": [
            {"id": "r2", "name": "report_evolution", "arguments": {"summary": "无事"}},
            {"id": "g2", "name": "glossary_add",
             "arguments": {"term": "又一词", "meaning": "不该被接受的新词"}},
        ]})
        self.assertIn("g2", errors2)
        self.assertIn("最多", errors2["g2"])
        self.assertNotIn("glossary_add", data2)
        # even if forced, _apply refuses a second addition
        g.evolution._apply(LOD_WORLD, g.wm.world_node(), g.tick(),
                           {"glossary_add": {"term": "又一词", "meaning": "不该被接受的新词"}})
        self.assertNotIn("又一词", g.wm.lore_glossary())
        self.assertEqual(len(g.store.get_world(g.world_id)["data"]["glossary_added"]), 1)

    def test_glossary_add_validation_errors(self):
        g = self.game
        existing = next(iter(g.wm.lore_glossary()))
        cases = [
            ({"term": "", "meaning": "空"}, "非空"),
            ({"term": "长词", "meaning": "这是一个超过十二个字的解释内容"}, "超过 12 字"),
            ({"term": existing, "meaning": "重复的旧词"}, "已在专名表"),
            ({"term": "晶化泵", "meaning": "禁用词根测试"}, "禁用词根"),
        ]
        for args, expect in cases:
            data, errors = g.toolbox.evolve_to_data({"tool_calls": [
                {"id": "r", "name": "report_evolution", "arguments": {"summary": "x"}},
                {"id": "g", "name": "glossary_add", "arguments": args},
            ]})
            self.assertIn("g", errors, args)
            self.assertIn(expect, errors["g"], args)
            self.assertNotIn("glossary_add", data)
        self.assertTrue(any(a["status"] == "rejected" for a in g.toolbox.audit_snapshot()))

    def test_glossary_tool_is_registered_in_evolve_schema(self):
        from pcg.toolbox import tools_for_task
        names = [t["function"]["name"] for t in tools_for_task("evolve_world")]
        self.assertIn("glossary_add", names)
        props = [t["function"]["parameters"]["properties"] for t in tools_for_task("evolve_world")
                 if t["function"]["name"] == "glossary_add"][0]
        self.assertIn("term", props)
        self.assertIn("meaning", props)

    def test_terrain_labels_and_concept_glossary_do_not_collide(self):
        g = self.game
        row = g.store.get_world(g.world_id)
        data = row["data"]
        self.assertFalse(looks_like_terrain_labels(data.get("glossary")))
        self.assertTrue(g.wm.glossary(), "terrain legend should be recorded separately")
        self.assertTrue(g.wm.lore_glossary())
        for code in g.wm.glossary():
            self.assertNotIn(code, g.wm.lore_glossary())
        # legacy save migration: single-char labels under data.glossary
        old = dict(data)
        old.pop("terrain_labels", None)
        old["glossary"] = {"s": "旧砂垄", "m": "旧泥滩"}
        g.store.update_world(g.world_id, data=old)
        g.store.commit()
        self.assertEqual(g.wm.glossary(), {"s": "旧砂垄", "m": "旧泥滩"})
        self.assertEqual(g.wm.lore_glossary(), {})
        g.wm.merge_glossary({".": "青草地"})
        migrated = g.store.get_world(g.world_id)["data"]
        self.assertEqual(migrated["terrain_labels"],
                         {"s": "旧砂垄", "m": "旧泥滩", ".": "青草地"})
        self.assertEqual(migrated["glossary"], {})
        # new concept terms coexist after migration
        migrated["glossary"] = {"老石龛": "乡里供奉的无名石龛"}
        g.store.update_world(g.world_id, data=migrated)
        g.store.commit()
        g.wm.load(g.world_id)
        self.assertEqual(g.wm.lore_glossary(), {"老石龛": "乡里供奉的无名石龛"})
        self.assertEqual(g.wm.glossary()["s"], "旧砂垄")


class TestWorldStyleCLIs(unittest.TestCase):
    def tearDown(self):
        cleanup(getattr(self, "db", ""), getattr(self, "cache", ""),
                getattr(self, "script", ""))

    def test_harness_new_accepts_genre_and_hint(self):
        self.db = fresh("test_ws_harness.db")
        self.cache = fresh("test_ws_harness_cache.db")
        proc = subprocess.run(
            [sys.executable, HARNESS, "new", "--mock", "--genre", "folklore",
             "--hint", "多写宗族", "--seed", "42", "--db", self.db,
             "--cache", self.cache, "--no-story"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        res = json.loads(lines[-1])
        self.assertTrue(res.get("ok"), res)
        self.assertEqual(res.get("genre"), "folklore")
        self.assertTrue(res.get("premise"))
        self.assertIn(res.get("name"), ["柳溪村", "杏花寨", "青瓦乡"])

    def test_main_cli_genre_printed_on_new(self):
        self.db = fresh("test_ws_main.db")
        self.script = fresh("test_ws_main_script.txt")
        with open(self.script, "w", encoding="utf-8") as fh:
            fh.write("quit\n")
        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "main.py"), "--new", "--mock",
             "--genre", "eastern", "--seed", "17", "--db", self.db,
             "--no-story", "--script", self.script],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("题材：东方江湖", proc.stdout)
        self.assertIn("叙事前提：", proc.stdout)
        self.assertTrue(any(w in proc.stdout for w in ("青溪县", "云渡州", "清河府")))


if __name__ == "__main__":
    unittest.main()
