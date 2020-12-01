"""Puzzle engine — deterministic puzzle generation and harness validation."""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

from .types import PuzzleTrigger

# ---------------------------------------------------------------------------
# Action verbs used by the heuristic to distinguish puzzle answers from
# normal gameplay actions.
# ---------------------------------------------------------------------------
_ACTION_VERBS = frozenset(
    {
        "go",
        "walk",
        "run",
        "move",
        "take",
        "get",
        "grab",
        "pick",
        "drop",
        "put",
        "open",
        "close",
        "use",
        "attack",
        "fight",
        "hit",
        "kill",
        "talk",
        "speak",
        "say",
        "ask",
        "look",
        "examine",
        "inspect",
        "search",
        "enter",
        "exit",
        "leave",
        "climb",
        "jump",
        "swim",
        "throw",
        "push",
        "pull",
        "turn",
        "read",
        "eat",
        "drink",
        "sleep",
        "wait",
        "inventory",
        "equip",
        "cast",
    }
)


# ---------------------------------------------------------------------------
# Riddle bank — curated per difficulty tier
# ---------------------------------------------------------------------------
_RIDDLE_BANK: dict[str, list[dict[str, Any]]] = {
    "easy": [
        {
            "question": "I have hands but I can't clap. What am I?",
            "answer": "clock",
            "accept_patterns": ["a clock", "watch", "a watch"],
            "hints": ["I hang on walls.", "I tell you something about the day.", "Tick tock."],
        },
        {
