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
        self._claude_bin = claude_bin
        self._cd = cd
        self._request_timeout = float(request_timeout)
        self._permission_mode = permission_mode
        self._tools = tools
        self._extra_args = [str(item) for item in (extra_args or []) if str(item).strip()]

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        command = self._build_command(request)
        returncode, stdout, stderr = await self._run_command(command)
        if returncode != 0:
