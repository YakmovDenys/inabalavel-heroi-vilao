from __future__ import annotations

from typing import Any, Awaitable, Callable, Protocol

from .types import LLMTurnOutput, TurnContext

# A progress callback receives a *phase* label and optional metadata dict.
