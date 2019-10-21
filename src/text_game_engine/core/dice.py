"""Dice engine — pure functions for skill checks and dice rolls."""

from __future__ import annotations

import random

from .types import DiceCheckOutcome, DiceCheckRequest, DiceCheckResult


def roll_d20() -> int:
    """Roll a single d20."""
