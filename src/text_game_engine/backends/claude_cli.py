from __future__ import annotations

import asyncio
import json
from typing import Any

from .base import ChatMessage, CompletionRequest, CompletionResult
from .prompt_formatting import (
    build_claude_structured_system_instructions,
    build_claude_structured_user_prompt,
)


class ClaudeCLIBackend:
    """Claude Code CLI backend using `--print` JSON output."""

    def __init__(
        self,
        *,
        model: str | None = None,
        claude_bin: str = "claude",
        cd: str | None = None,
        request_timeout: float = 180.0,
        permission_mode: str = "dontAsk",
        tools: str | None = "",
        extra_args: list[str] | None = None,
    ):
        self._model = model
