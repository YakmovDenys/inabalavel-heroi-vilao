from __future__ import annotations

import asyncio
import json
from typing import Any

from .base import ChatMessage, CompletionRequest, CompletionResult
from .prompt_formatting import (
    build_structured_system_instructions,
    build_structured_user_prompt,
)


class GeminiCLIBackend:
    """Gemini CLI backend using non-interactive JSON output."""

    _TEXT_COMPLETION_INSTRUCTIONS = (
        "You are being used as a text-completion backend, not as a coding agent. "
        "Do not inspect the workspace, read files, run shell commands, or infer hidden tasks "
        "from nearby repositories unless the prompt explicitly asks for that. Respond directly "
        "to the prompt content only."
    )

    def __init__(
        self,
        *,
        model: str | None = None,
