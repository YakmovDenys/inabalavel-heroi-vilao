from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


ChatRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: ChatRole
    content: str


@dataclass(frozen=True)
