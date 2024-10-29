"""Tests for the puzzle engine module."""

from __future__ import annotations

from text_game_engine.core.puzzles import PuzzleEngine, PuzzleState
from text_game_engine.core.types import PuzzleTrigger


class TestPuzzleGeneration:
    def test_riddle_easy(self):
        trigger = PuzzleTrigger(puzzle_type="riddle", context="a sphinx blocks the way", difficulty="easy")
        state = PuzzleEngine.generate(trigger)
        assert state.puzzle_type == "riddle"
        assert state.difficulty == "easy"
        assert state.question
        assert state.answer
        assert not state.solved
        assert not state.failed
        assert state.attempts == 0

    def test_riddle_medium(self):
        trigger = PuzzleTrigger(puzzle_type="riddle", context="ancient door puzzle", difficulty="medium")
        state = PuzzleEngine.generate(trigger)
        assert state.puzzle_type == "riddle"
        assert state.question

    def test_riddle_hard(self):
        trigger = PuzzleTrigger(puzzle_type="riddle", context="wizard's final test", difficulty="hard")
