from __future__ import annotations

import asyncio

from text_game_engine.core.engine import GameEngine
from text_game_engine.core.types import LLMTurnOutput
from text_game_engine.persistence.sqlalchemy import (
    SQLAlchemyUnitOfWork,
    build_engine,
    build_session_factory,
    create_schema,
)
from text_game_engine.game_emulator import GameEmulator


class StoryLLM:
    async def complete_turn(self, context):
        action = context.action.strip().lower()
        if "door" in action:
            return LLMTurnOutput(
                narration="The bronze door groans open, revealing a lantern-lit stair.",
                player_state_update={
