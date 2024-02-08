"""Tests for engine integration of dice, puzzle, and minigame systems."""

from __future__ import annotations

from dataclasses import asdict
from unittest.mock import MagicMock

from text_game_engine.core.engine import GameEngine
from text_game_engine.core.minigames import MinigameEngine, MinigameState
from text_game_engine.core.puzzles import PuzzleEngine, PuzzleState
from text_game_engine.core.types import (
    DiceCheckOutcome,
    DiceCheckRequest,
    DiceCheckResult,
    LLMTurnOutput,
    MinigameChallenge,
    PuzzleTrigger,
    ResolveTurnInput,
    TurnContext,
)


class TestResolveDiceCheckIntegration:
    def test_dice_check_success_merges_into_output(self):
        llm_output = LLMTurnOutput(
            narration="You try to force the gate.",
            state_update={"gate": "closed"},
            player_state_update={},
            xp_awarded=0,
        )
        llm_output.dice_check = DiceCheckRequest(
            attribute="strength",
            dc=5,
            context="forcing the gate",
            on_success=DiceCheckOutcome(
                narration="The gate swings open!",
                state_update={"gate": "open"},
                player_state_update={"location": "courtyard"},
