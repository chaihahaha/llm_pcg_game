"""Story director + real-time NPC dialogue (both fully LLM-generated).

The narrator keeps the model's *working context* tiny by never resending the
world: it sends a world bible (fixed), a short player brief, and a digest of
recent events/dialogue.  Long-term memory lives in SQLite, not in the prompt.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from . import prompts
from .config import cfg_get
from .db import Store
from .llm import LLMClient
from .rng import hash_int
from .world import WorldManager


class Narrator:
    def __init__(self, store: Store, llm: LLMClient, cfg: Dict[str, Any], wm: WorldManager,
                 logger=None, rules=None):
        self.store = store
        self.llm = llm
        self.cfg = cfg
        self.wm = wm
        self.logger = logger
        self.rules = rules
        self.world_id = wm.world_id
        self.max_turns = int(cfg_get(cfg, "context.max_dialogue_turns", 6))
        self.max_event_digest = int(cfg_get(cfg, "context.max_event_digest", 12))
        self.memory_keep = int(cfg_get(cfg, "context.npc_memory_keep", 24))

    # ------------------------------------------------------------------ briefs
    def player_brief(self, player) -> str:
        quest = self.current_quest()
        return (f"玩家：{player.data['name']}，等级 {player.data['level']}，"
                f"HP {player.hp}/{player.data['hp_max']}，金币 {player.data['gold']}，"
                f"坐标 ({player.x},{player.y})"
                + (f"，当前任务「{quest['title']}」" if quest else "，暂无任务"))

    def place_name(self, x: int, y: int) -> str:
        chunk = self.wm.ensure_node(3, x, y)
        zone = self.wm.ensure_node(2, x, y)
        return f"{zone.get('name','')}·{chunk.get('name','')}（{x},{y}）"

    def local_rumors(self, x: int, y: int) -> str:
        events = self.store.events_for_player(self.world_id, x, y, 48, self.max_event_digest)
        return prompts.digest_events(events, self.max_event_digest)

    # ------------------------------------------------------------------ story
    def current_quest(self) -> Optional[dict]:
        return self.store.current_story(self.world_id)

    def saga(self, limit: int = 6) -> str:
        """The player's history of arcs — the anti-amnesia ledger for the story."""
        rows = self.store.story_history(self.world_id, limit=limit)
        out = []
        for s in reversed(rows):
            objective = (s.get("data") or {}).get("objective") or ""
            out.append(f"[{s['state']}] {s['title']}：{(s['summary'] or '')[:70]}"
                       + (f"（目标：{objective[:40]}）" if objective else ""))
        return "\n".join(out)

    def maybe_new_story(self, player, force: bool = False) -> Optional[dict]:
        if self.current_quest() and not force:
            return None
        quest = self.current_quest()
        recent = prompts.digest_events(
            self.store.events_for_player(self.world_id, player.x, player.y, 64, self.max_event_digest),
            self.max_event_digest)
        world_events = prompts.digest_events(
            self.store.recent_events(self.world_id, lods=[0, 1], limit=self.max_event_digest),
            self.max_event_digest)
        seed = hash_int("story", self.world_id, player.x, player.y, self.store.get_meta("tick", 0),
                        mod=2 ** 31)
        text = prompts.story_task(seed, self.player_brief(player), self.wm.world_bible(), recent,
                                  quest["summary"] if quest else "", self.saga(),
                                  world_events)
        msgs = prompts.build(self.wm.world_bible(), text)
        data = self.llm.json(msgs, task="story", default={})
        title = str(data.get("title") or "").strip()
        if not title:
            return None
        if quest:
            self.store.resolve_story(quest["id"], "replaced")
        self.store.set_story(
            self.world_id, int(self.store.get_meta("tick", 0) or 0), title,
            str(data.get("summary") or ""), "active",
            {"objective": str(data.get("objective") or ""),
             "stakes": str(data.get("stakes") or ""),
             "hint": str(data.get("hint") or "")},
        )
        self.store.add_event(self.world_id, int(self.store.get_meta("tick", 0) or 0), 3, None,
                             player.x, player.y, "story", "",
                             {"action": "quest_started", "quest": title}, source="engine")
        self.store.commit()
        return self.store.current_story(self.world_id)

    def complete_story(self) -> None:
        quest = self.current_quest()
        if quest:
            self.store.resolve_story(quest["id"], "done")
            self.store.commit()

    # --------------------------------------------------------------- dialogue
    def npc_memory_digest(self, npc: dict, limit: int = 10) -> str:
        mem = self.store.npc_memories(npc["id"], limit=limit)
        if not mem:
            return ""
        lines = []
        for m in mem:
            about = f"（关于{m['about']}）" if m.get("about") else ""
            lines.append(f"- [{m['kind']}]{about} {m['text']}")
        return "\n".join(lines)

    # Traits are produced by the model itself; the engine only maps them to
    # stable identifiers so the *rule* below can be enforced.  No description of
    # any condition is authored here.
    SENSORY_HINTS = {
        "blindness": ("盲", "失明", "眼瞎", "无视", "blind"),
        "deafness": ("聋", "耳背", "deaf"),
        "muteness": ("哑", "失语", "mute"),
        "lameness": ("跛", "瘸", "lame"),
        "one_eye": ("独眼", "单眼", "one-eyed"),
    }

    CONSTRAINT_RULE = ("以上是硬约束：凡与该特征冲突的感知、动作或描述都做不到；"
                       "做不到就承认，不要假装能做到。")

    def npc_constraints(self, npc: dict) -> List[str]:
        """Return the NPC's own traits plus the rule that makes them binding."""
        traits = [str(t).strip() for t in ((npc.get("state") or {}).get("traits") or []) if t]
        blob = " ".join([npc.get("name", ""), npc.get("role", ""), npc.get("personality", ""),
                         " ".join(traits)])
        tags = [key for key, hints in self.SENSORY_HINTS.items()
                if any(h in blob for h in hints)]
        if not traits and not tags:
            return []
        declared = "、".join(dict.fromkeys(traits + tags))
        return [f"traits: {declared}", self.CONSTRAINT_RULE]

    def stance_digest(self, npc: dict) -> str:
        """How this NPC feels about the player, spelled out as a constraint.

        Derived from real state (hostility, injuries, the npc->player relation
        edge and its grudge memories) rather than left for the model to guess.
        """
        from .sim import sim_state

        sim = sim_state(npc)
        bits = []
        if npc.get("hostile"):
            bits.append("敌视（已经对你动过手）")
        rel = [r for r in self.store.relations_for(self.world_id, "npc", npc["name"], limit=6)
               if r["other_kind"] == "player"]
        if rel:
            r = rel[0]
            bits.append(f"与你的关系：{r['kind']}({r['value']})")
        grudges = [m for m in self.store.npc_memories(npc["id"], limit=8, kinds=["grudge"])]
        if grudges:
            bits.append("你记得他做过：" + "；".join(m["text"][:40] for m in grudges[:2]))
        hp, hp_max = int(npc["hp"]), int(npc["hp_max"]) or 1
        if hp < hp_max:
            bits.append(f"你身上有伤（HP {hp}/{hp_max}，伤口还在疼）")
        bits.append(f"当前情绪：{npc.get('mood', '平静')}")
        bits.append(f"需求：饥饿{sim['hunger']:.0f} 疲惫{sim['fatigue']:.0f} "
                    f"愤怒{sim['anger']:.0f} 士气{sim['morale']:.0f}")
        return "；".join(bits)

    def npc_history_digest(self, npc: dict, limit: int = 3) -> str:
        """What this NPC actually lived through, straight from the event log.

        Keeps dialogue tied to recorded facts, so the NPC cannot describe
        events that never happened or contradict the archive.
        """
        rows = self.store.events_mentioning(self.world_id, npc["name"], limit=limit)
        return "；".join(f"[第{e['tick'] // 24 + 1}天]{e['summary'][:60]}" for e in rows)

    def npc_relation_digest(self, npc: dict, limit: int = 6) -> str:
        rels = self.store.relations_for(self.world_id, "npc", npc["name"], limit=limit)
        if not rels:
            return ""
        return "；".join(f"{r['kind']}({r['value']}) {r['other_name']}" for r in rels)

    def talk(self, player, npc: dict, line: str) -> Dict[str, Any]:
        hist_rows = self.store.recent_dialogue(npc["id"], self.max_turns * 2)
        history = "\n".join(
            f"{'玩家' if r['role'] == 'player' else npc['name']}：{r['content'][:120]}"
            for r in hist_rows)
        quest = self.current_quest()
        place = self.place_name(npc["x"], npc["y"])
        seed = hash_int("dlg", npc["id"], self.store.get_meta("tick", 0), mod=2 ** 31)
        text = prompts.dialogue_task(
            seed, npc, self.wm.world_bible(), place, self.local_rumors(npc["x"], npc["y"]),
            history, line, (f"{quest['title']}：{str(quest.get('data',{}).get('objective',''))}"
                            if quest else ""),
            memories=self.npc_memory_digest(npc),
            relations=self.npc_relation_digest(npc),
            npc_history=self.npc_history_digest(npc),
            stance=self.stance_digest(npc),
            constraints="；".join(self.npc_constraints(npc)))
        msgs = prompts.build(self.wm.world_bible(), text)
        data = self.llm.json(msgs, task="dialogue", default={})
        reply = str(data.get("reply") or "……").strip()
        attacked = str(data.get("action") or "") == "attack"
        if attacked and npc.get("alive", 1):
            # the model chose violence: make it real, not decorative
            dmg = max(1, int(npc["atk"]) - int(player.data["def"]) + 1)
            player.damage(dmg)
            reply = reply or f"{npc['name']}不再多言，直接动了手。"
        # the world's own laws (and any patch) get the last word on speech
        if self.rules is not None:
            hooked = self.rules.call("speech", {"npc": npc["name"], "reply": reply,
                                                "mood": data.get("mood", "")}, default=None)
            if isinstance(hooked, str) and hooked:
                reply = hooked
            reply = self.rules.sanitize_speech(reply)
        tick = int(self.store.get_meta("tick", 0) or 0)
        self.store.add_dialogue(self.world_id, npc["id"], tick, "player", line)
        self.store.add_dialogue(self.world_id, npc["id"], tick, "npc", reply)
        if data.get("mood"):
            self.store.update_npc(npc["id"], mood=str(data["mood"])[:16], updated_tick=tick)

        # persist what this NPC now knows, and how it feels about the player
        for mem in (data.get("memories") or [])[:3]:
            if isinstance(mem, dict) and mem.get("text"):
                self.store.add_memory(self.world_id, npc["id"], tick,
                                      str(mem.get("kind", "fact"))[:16],
                                      str(mem["text"])[:200], about=str(mem.get("about", ""))[:32])
        for rel in (data.get("relation_changes") or [])[:2]:
            if isinstance(rel, dict):
                self.store.upsert_relation(
                    self.world_id, "npc", npc["name"], "player", player.data["name"],
                    kind=str(rel.get("kind", "中立"))[:16],
                    value=int(rel.get("value", 0) or 0),
                    note=str(rel.get("note", ""))[:160], tick=tick)
        self.store.prune_memories(npc["id"], keep=self.memory_keep)
        self.consolidate_memories(npc)

        action = str(data.get("action") or "none")
        created_quest = None
        if action == "quest":
            ad = data.get("action_data") or {}
            title = str(ad.get("quest_title") or "").strip()
            if title:
                if quest:
                    self.store.resolve_story(quest["id"], "replaced")
                self.store.set_story(self.world_id, tick, title,
                                     str(ad.get("quest_summary") or ""), "active",
                                     {"source_npc": npc["name"], "objective": str(ad.get("quest_summary") or "")})
                created_quest = self.store.current_story(self.world_id)
        self.store.prune_dialogue(self.world_id)
        self.store.commit()
        return {"reply": reply, "mood": data.get("mood", ""), "action": action,
                "quest": created_quest}

    def consolidate_memories(self, npc: dict) -> bool:
        """Compress an NPC's overflowing memory instead of silently dropping it.

        Forgetting the oldest entries verbatim is exactly the amnesia we are
        trying to avoid, so when the ledger grows past ``memory_keep`` we ask
        the model to fold it down, keeping every grudge, promise and name.
        """
        if self.store.memory_count(npc["id"]) <= self.memory_keep:
            return False
        mem = self.store.npc_memories(npc["id"], limit=60)
        text = "\n".join(f"- [{m['kind']}]{'（关于' + m['about'] + '）' if m['about'] else ''} {m['text']}"
                         for m in mem)
        seed = hash_int("memory", npc["id"], self.store.get_meta("tick", 0), mod=2 ** 31)
        msgs = prompts.build(self.wm.world_bible(),
                             prompts.memory_consolidate_task(seed, npc, text))
        data = self.llm.json(msgs, task="memory", max_tokens=700, temperature=0.4, default={})
        merged = [m for m in (data.get("memories") or []) if isinstance(m, dict) and m.get("text")][:10]
        if not merged:
            return False
        tick = int(self.store.get_meta("tick", 0) or 0)
        # keep the newest few verbatim, replace the rest with the consolidation
        recent = self.store.npc_memories(npc["id"], limit=3)
        self.store.conn.execute("DELETE FROM npc_memory WHERE npc_id=?", (npc["id"],))
        for m in merged:
            self.store.add_memory(self.world_id, npc["id"], tick, "history",
                                  str(m["text"])[:200], about=str(m.get("about", ""))[:32])
        for m in recent:
            self.store.add_memory(self.world_id, npc["id"], m["tick"], m["kind"],
                                  m["text"], about=m["about"])
        self.store.commit()
        if self.logger:
            self.logger.info("consolidated %d memories of %s into %d",
                             len(mem), npc["name"], len(merged))
        return True

    # ------------------------------------------------------------- narration
    def narrate_pending(self, limit: int = 12, force: bool = False) -> int:
        """Turn engine-produced facts into prose.

        The substrate emits structured facts only (``source="engine"``,
        ``summary=""``) because the engine must not author world narrative.  The
        model writes the history text here, once per fact, and the result is
        stored so it is never re-generated.
        """
        pending = self.store.pending_events(self.world_id, limit=limit)
        if not pending:
            return 0
        for batch in (pending[i:i + limit] for i in range(0, len(pending), limit)):
            facts = "\n".join(f"{i}: {json.dumps(e['data'], ensure_ascii=False)}"
                              for i, e in enumerate(batch))
            seed = hash_int("narrate", self.world_id, batch[0]["id"], mod=2 ** 31)
            msgs = prompts.build(self.wm.world_bible(),
                                 prompts.narrate_task(seed, self.wm.world_bible(), facts))
            data = self.llm.json(msgs, task="narrate", max_tokens=900, temperature=0.7,
                                 default={})
            written = 0
            for line in (data.get("lines") or []):
                try:
                    idx = int(line.get("i"))
                except (TypeError, ValueError):
                    continue
                text = str(line.get("text", "")).strip()
                if 0 <= idx < len(batch) and text:
                    self.store.set_event_summary(int(batch[idx]["id"]), text)
                    written += 1
            self.store.commit()
            if written == 0:
                break
        return len(pending)

    # ---------------------------------------------------------------- flavour
    def combat_flavor(self, attacker: str, defender: str, result: str, place: str) -> str:
        seed = hash_int("flavor", attacker, defender, self.store.get_meta("tick", 0), mod=2 ** 31)
        text = prompts.flavor_task(seed, attacker, defender, result, place)
        msgs = prompts.build(self.wm.world_bible(), text)
        data = self.llm.json(msgs, task="flavor", default={})
        return str(data.get("text") or "").strip()
