"""Tests for the dice engine module."""

from __future__ import annotations

import random

from text_game_engine.core.dice import (
    attribute_modifier,
    format_dice_result,
    resolve_dice_check,
    roll,
    roll_d20,
    skill_check,
)
from text_game_engine.core.types import DiceCheckOutcome, DiceCheckRequest, DiceCheckResult


