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

