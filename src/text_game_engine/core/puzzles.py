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
            "question": "I have a head and a tail but no body. What am I?",
            "answer": "coin",
            "accept_patterns": ["a coin", "penny", "a penny"],
            "hints": ["You might flip me.", "I'm found in pockets.", "I'm currency."],
        },
        {
            "question": "What has keys but no locks?",
            "answer": "piano",
            "accept_patterns": ["a piano", "keyboard", "a keyboard"],
            "hints": ["I make music.", "I have black and white parts.", "You press my keys."],
        },
        {
            "question": "What has a neck but no head?",
            "answer": "bottle",
            "accept_patterns": ["a bottle"],
            "hints": ["I can hold liquid.", "I'm often made of glass.", "You drink from me."],
        },
        {
            "question": "What can you catch but not throw?",
            "answer": "cold",
            "accept_patterns": ["a cold", "the cold"],
            "hints": ["You might stay in bed with me.", "I'm not a ball.", "Achoo!"],
        },
        {
            "question": "What gets wetter the more it dries?",
            "answer": "towel",
            "accept_patterns": ["a towel"],
            "hints": ["You use me after bathing.", "I'm made of cloth.", "I hang in bathrooms."],
        },
        {
            "question": "What has an eye but cannot see?",
            "answer": "needle",
            "accept_patterns": ["a needle"],
            "hints": ["I'm used with thread.", "I'm very sharp.", "Tailors use me."],
        },
        {
            "question": "I go up but never come down. What am I?",
            "answer": "age",
            "accept_patterns": ["your age", "my age"],
            "hints": ["Everyone has me.", "I increase with time.", "Birthdays mark me."],
        },
        {
            "question": "What has teeth but cannot bite?",
            "answer": "comb",
            "accept_patterns": ["a comb"],
            "hints": ["You use me on your head.", "I help with tangles.", "I'm found on a dresser."],
        },
        {
            "question": "What can travel around the world while staying in a corner?",
            "answer": "stamp",
            "accept_patterns": ["a stamp", "postage stamp", "a postage stamp"],
            "hints": ["I go on envelopes.", "The post office sells me.", "I'm small and sticky."],
        },
