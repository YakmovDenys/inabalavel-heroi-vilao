from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class TimerInstruction:
    delay_seconds: int
    event_text: str
    interruptible: bool = True
    interrupt_action: Optional[str] = None
    interrupt_scope: str = "global"


@dataclass
class GiveItemInstruction:
    item: str
    to_actor_id: Optional[str] = None
    to_discord_mention: Optional[str] = None


@dataclass
class DiceCheckOutcome:
    narration: str
    state_update: dict[str, Any] = field(default_factory=dict)
    player_state_update: dict[str, Any] = field(default_factory=dict)
    xp_awarded: int = 0


@dataclass
class DiceCheckRequest:
    attribute: str
    dc: int
    context: str
    on_success: DiceCheckOutcome
    on_failure: DiceCheckOutcome


@dataclass
class DiceCheckResult:
    attribute: str
    attribute_value: int
    dc: int
    roll: int
    modifier: int
    total: int
    success: bool
    context: str


@dataclass
class PuzzleTrigger:
    puzzle_type: str
    context: str
    difficulty: str = "medium"


@dataclass
class MinigameChallenge:
    game_type: str
    opponent_slug: str
    stakes: str = ""


@dataclass
class LLMTurnOutput:
    narration: str
    reasoning: Optional[str] = None
    scene_output: dict[str, Any] | None = None
    state_update: dict[str, Any] = field(default_factory=dict)
    summary_update: Optional[str] = None
