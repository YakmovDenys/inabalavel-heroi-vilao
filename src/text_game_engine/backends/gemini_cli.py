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

