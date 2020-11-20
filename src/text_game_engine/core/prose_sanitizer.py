"""Strip recurrent LLM prose tics from generated narration.

The LLM repeatedly produces these patterns even with explicit prompt-level
bans, so they are stripped post-generation as a hard guarantee. Only
unquoted spans are touched — anything inside ``"..."`` is preserved verbatim
since that is character-voice dialogue and should never be mutated.

Patterns stripped:
1. ``A beat.`` / ``A beat of <word>.`` — lazy temporal markers.
2. ``Not <word>. <Word>.`` paired-fragment redefinitions ("Not pity. Recognition.").
3. Standalone single-word emotional-tag sentences from a blocklist
   ("Filing." / "Processing." / "Staying." / etc.).
4. Stray closing TTS tags such as ``</quiet>`` or ``[/emotive]``.
"""

from __future__ import annotations

import re

_BANNED_TAG_WORDS: frozenset[str] = frozenset(
    {
        # State/posture labels
        "absent",
        "certain",
        "connected",
        "direct",
        "filing",
        "flat",
        "holding",
        "naming",
        "noting",
        "present",
        "processing",
        "recognition",
        "recognizing",
        "registering",
        "silent",
        "soft",
        "staying",
        "steady",
        "still",
        "tracking",
        "unhurried",
        "watching",
        "wordless",
        "wrecked",
        # Paired-fragment companions (often the X in "Not X.")
        "accusation",
        "defense",
        "dismissal",
        "mocking",
        "pity",
        "question",
        "teasing",
        "testing",
    }
)

_A_BEAT_RE = re.compile(
    r"(?<![\w'])A beat(?:\s+of\s+\w+)?\.(?=\s|$|[\"')])",
)
_NOT_X_Y_RE = re.compile(
    r"(?<![\w'])Not\s+[A-Za-z]+\.\s+[A-Z][A-Za-z]+\.(?=\s|$|[\"')])",
)
_TAG_FRAGMENT_RE = re.compile(
    r"(?<![\w'])([A-Z][a-z]+)\.(?=\s|$|[\"')])",
