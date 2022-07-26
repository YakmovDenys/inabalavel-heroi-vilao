from __future__ import annotations

import asyncio
import json
from typing import Any

from .base import ChatMessage, CompletionRequest, CompletionResult
from .prompt_formatting import (
    build_structured_system_instructions,
    build_structured_user_prompt,
)


class OpenCodeCLIBackend:
    """OpenCode CLI backend using `opencode run --format json`."""

    _TEXT_COMPLETION_INSTRUCTIONS = (
        "You are being used as a text-completion backend, not as a coding agent. "
        "Do not inspect files, run commands, or infer hidden tasks from the workspace unless "
        "the prompt explicitly asks for that. Respond directly to the prompt content only."
    )

    def __init__(
        self,
        *,
        model: str | None = None,
        opencode_bin: str = "opencode",
        cd: str | None = None,
        request_timeout: float = 180.0,
        agent: str | None = None,
        variant: str | None = None,
        extra_args: list[str] | None = None,
    ):
        self._model = model
        self._opencode_bin = opencode_bin
        self._cd = cd
        self._request_timeout = float(request_timeout)
