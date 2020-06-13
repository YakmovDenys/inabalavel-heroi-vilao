"""Minigame framework — harness-managed game state machines."""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass, field
from typing import Any

from .types import MinigameChallenge

# ---------------------------------------------------------------------------
# MinigameState dataclass
# ---------------------------------------------------------------------------

@dataclass
class MinigameState:
    """Serializable minigame state in campaign_state['_active_minigame']."""

    game_type: str
    opponent_slug: str
    stakes: str
    board: Any = None
    player_mark: str = "X"
    npc_mark: str = "O"
    status: str = "player_turn"  # player_turn, npc_turn, player_won, npc_won, draw
    turn_count: int = 0
    max_turns: int = 50
    # Extra state for multi-round games
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_type": self.game_type,
            "opponent_slug": self.opponent_slug,
            "stakes": self.stakes,
            "board": self.board,
            "player_mark": self.player_mark,
            "npc_mark": self.npc_mark,
            "status": self.status,
            "turn_count": self.turn_count,
            "max_turns": self.max_turns,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MinigameState:
        return cls(
            game_type=str(data.get("game_type", "")),
            opponent_slug=str(data.get("opponent_slug", "")),
            stakes=str(data.get("stakes", "")),
            board=data.get("board"),
            player_mark=str(data.get("player_mark", "X")),
            npc_mark=str(data.get("npc_mark", "O")),
