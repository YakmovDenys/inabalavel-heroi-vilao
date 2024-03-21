from __future__ import annotations

import asyncio

from sqlalchemy import select

from text_game_engine.core.engine import GameEngine
from text_game_engine.core.types import LLMTurnOutput, ResolveTurnInput, TimerInstruction
from text_game_engine.persistence.sqlalchemy.models import Embedding, Snapshot, Timer, Turn
from text_game_engine.game_emulator import GameEmulator


class StubLLM:
    def __init__(self, output: LLMTurnOutput):
        self.output = output

    async def complete_turn(self, context, **kwargs):
        return self.output


def test_game_compat_play_action_returns_narration(uow_factory, session_factory, seed_campaign_and_actor):
    async def run_test():
        llm = StubLLM(LLMTurnOutput(narration="Compat narration"))
        engine = GameEngine(uow_factory=uow_factory, llm=llm)
        compat = GameEmulator(game_engine=engine, session_factory=session_factory)

        compat.get_or_create_player(seed_campaign_and_actor["campaign_id"], seed_campaign_and_actor["actor_id"])

        out = await compat.play_action(
            campaign_id=seed_campaign_and_actor["campaign_id"],
            actor_id=seed_campaign_and_actor["actor_id"],
            action="look",
            manage_claim=True,
        )
        assert out is not None
        assert out.startswith("Compat narration")
        assert "\n\nInventory: empty" in out

    asyncio.run(run_test())


def test_game_compat_begin_end_claim(uow_factory, session_factory, seed_campaign_and_actor):
    async def run_test():
        llm = StubLLM(LLMTurnOutput(narration="noop"))
        engine = GameEngine(uow_factory=uow_factory, llm=llm)
        compat = GameEmulator(game_engine=engine, session_factory=session_factory)

        campaign_id, err = await compat.begin_turn(seed_campaign_and_actor["campaign_id"], seed_campaign_and_actor["actor_id"])
        assert campaign_id == seed_campaign_and_actor["campaign_id"]
        assert err is None

        # duplicate begin while claimed -> old behavior shape returns (None, None)
        campaign_id2, err2 = await compat.begin_turn(seed_campaign_and_actor["campaign_id"], seed_campaign_and_actor["actor_id"])
        assert campaign_id2 is None
        assert err2 is None

        compat.end_turn(seed_campaign_and_actor["campaign_id"], seed_campaign_and_actor["actor_id"])
        campaign_id3, err3 = await compat.begin_turn(seed_campaign_and_actor["campaign_id"], seed_campaign_and_actor["actor_id"])
        assert campaign_id3 == seed_campaign_and_actor["campaign_id"]
        assert err3 is None

    asyncio.run(run_test())


def test_game_compat_register_timer_message(uow_factory, session_factory, seed_campaign_and_actor):
    async def run_test():
        llm = StubLLM(
            LLMTurnOutput(
                narration="timer scene",
                timer_instruction=TimerInstruction(delay_seconds=60, event_text="Event"),
            )
        )
        engine = GameEngine(uow_factory=uow_factory, llm=llm)
        compat = GameEmulator(game_engine=engine, session_factory=session_factory)

        compat.get_or_create_player(seed_campaign_and_actor["campaign_id"], seed_campaign_and_actor["actor_id"])

        result = await engine.resolve_turn(
            ResolveTurnInput(
                campaign_id=seed_campaign_and_actor["campaign_id"],
                actor_id=seed_campaign_and_actor["actor_id"],
                action="wait",
