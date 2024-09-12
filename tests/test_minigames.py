"""Tests for the minigame framework module."""

from __future__ import annotations

from text_game_engine.core.minigames import MinigameEngine, MinigameState
from text_game_engine.core.types import MinigameChallenge


class TestTicTacToe:
    def _new_game(self) -> MinigameState:
        challenge = MinigameChallenge(
            game_type="tic_tac_toe",
            opponent_slug="tavern-keeper",
            stakes="a free drink",
        )
        return MinigameEngine.new_game(challenge)

    def test_new_game_state(self):
        state = self._new_game()
        assert state.game_type == "tic_tac_toe"
        assert state.opponent_slug == "tavern-keeper"
        assert state.status == "player_turn"
        assert state.board is not None
        assert len(state.board) == 3
        assert all(len(row) == 3 for row in state.board)

    def test_valid_move(self):
        state = self._new_game()
        valid, msg = MinigameEngine.player_move(state, "A1")
        assert valid
        assert state.board[0][0] == "X"

    def test_invalid_position(self):
        state = self._new_game()
        valid, msg = MinigameEngine.player_move(state, "Z9")
        assert not valid
        assert "Invalid" in msg

    def test_position_taken(self):
        state = self._new_game()
        MinigameEngine.player_move(state, "center")
        # NPC will have moved somewhere too; try the same spot
        valid, msg = MinigameEngine.player_move(state, "center")
        assert not valid
        assert "taken" in msg.lower()

    def test_npc_auto_plays(self):
        state = self._new_game()
        MinigameEngine.player_move(state, "A1")
