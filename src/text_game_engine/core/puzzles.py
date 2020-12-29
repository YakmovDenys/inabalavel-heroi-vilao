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
    ],
    "medium": [
        {
            "question": "I have cities but no houses, forests but no trees, water but no fish. What am I?",
            "answer": "map",
            "accept_patterns": ["a map"],
            "hints": ["I represent something larger.", "Explorers carry me.", "I show you where to go."],
        },
        {
            "question": "The more you take, the more you leave behind. What am I?",
            "answer": "footsteps",
            "accept_patterns": ["footstep", "steps", "footprints", "footprint"],
            "hints": ["Think about walking.", "You leave these in sand.", "They're on the ground behind you."],
        },
        {
            "question": "I speak without a mouth and hear without ears. I have no body but I come alive with wind. What am I?",
            "answer": "echo",
            "accept_patterns": ["an echo"],
            "hints": ["Mountains know me well.", "I repeat what you say.", "I'm a reflection of sound."],
        },
        {
            "question": "What can fill a room but takes up no space?",
            "answer": "light",
            "accept_patterns": ["sunlight", "darkness"],
            "hints": ["Flip a switch.", "I travel very fast.", "Without me you can't see."],
        },
        {
            "question": "I have lakes with no water, mountains with no stone, and cities with no buildings. What am I?",
            "answer": "map",
            "accept_patterns": ["a map"],
            "hints": ["I'm flat.", "Cartographers make me.", "I represent the world."],
        },
        {
            "question": "What is seen in the middle of March and April that can't be seen at the beginning or end of either month?",
            "answer": "r",
            "accept_patterns": ["the letter r", "letter r"],
            "hints": ["Think about the words, not the calendar.", "It's a single character.", "Look at the spelling."],
        },
        {
            "question": "What has a heart that doesn't beat?",
            "answer": "artichoke",
            "accept_patterns": ["an artichoke"],
            "hints": ["I'm a vegetable.", "My heart is the best part to eat.", "I have layered leaves."],
        },
        {
            "question": "I can be cracked, made, told, and played. What am I?",
            "answer": "joke",
            "accept_patterns": ["a joke", "jokes"],
            "hints": ["I make people laugh.", "Comedians deal in me.", "I have a punchline."],
        },
        {
            "question": "What disappears as soon as you say its name?",
            "answer": "silence",
            "accept_patterns": ["the silence"],
            "hints": ["It's the absence of something.", "Libraries prefer me.", "Speaking destroys me."],
        },
        {
            "question": "What has words but never speaks?",
            "answer": "book",
            "accept_patterns": ["a book", "books"],
            "hints": ["You find me in libraries.", "I have pages.", "Authors create me."],
        },
    ],
    "hard": [
        {
            "question": "I am not alive, but I grow; I don't have lungs, but I need air; I don't have a mouth, but water kills me. What am I?",
            "answer": "fire",
            "accept_patterns": ["a fire", "flame", "a flame"],
            "hints": ["I'm hot.", "I consume fuel.", "Firefighters fight me."],
        },
        {
            "question": "I can be long or short, grown or bought, painted or left bare, round or square. What am I?",
            "answer": "nails",
            "accept_patterns": ["nail", "a nail", "fingernails", "fingernail"],
            "hints": ["You have them on your body.", "Hammers work with one kind of me.", "Manicurists know me well."],
        },
        {
            "question": "What English word has three consecutive double letters?",
            "answer": "bookkeeper",
            "accept_patterns": ["book-keeper", "book keeper"],
            "hints": ["Think about someone who manages records.", "oo, kk, ee.", "It's a profession."],
        },
        {
            "question": "I turn once, what is out will not get in. I turn again, what is in will not get out. What am I?",
            "answer": "key",
            "accept_patterns": ["a key", "lock", "a lock"],
            "hints": ["I work with doors.", "I'm made of metal.", "You carry me on a ring."],
        },
