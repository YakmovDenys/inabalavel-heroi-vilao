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
        state = PuzzleEngine.generate(trigger)
        assert state.question
        assert len(state.hints) > 0

    def test_math_easy(self):
        trigger = PuzzleTrigger(puzzle_type="math", context="merchant math", difficulty="easy")
        state = PuzzleEngine.generate(trigger)
        assert state.puzzle_type == "math"
        assert state.answer.lstrip("-").isdigit()

    def test_math_medium(self):
        trigger = PuzzleTrigger(puzzle_type="math", context="lock combination", difficulty="medium")
        state = PuzzleEngine.generate(trigger)
        assert state.answer

    def test_math_hard(self):
        trigger = PuzzleTrigger(puzzle_type="math", context="two crate problem", difficulty="hard")
        state = PuzzleEngine.generate(trigger)
        assert "crate" in state.question.lower() or state.answer.lstrip("-").isdigit()

