from __future__ import annotations

from typing import Any, Awaitable, Callable, Protocol

from .types import LLMTurnOutput, TurnContext

# A progress callback receives a *phase* label and optional metadata dict.
# It may be sync (returning None) or async (returning an awaitable).
# Callers must treat it as best-effort: exceptions are swallowed and sync
# return values are accepted.
#
# Defined phases (open-ended — implementations may add more):
