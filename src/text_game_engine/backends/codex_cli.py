from __future__ import annotations

import asyncio
import json
from typing import Any

from .base import ChatMessage, CompletionRequest, CompletionResult
from .prompt_formatting import (
    build_codex_structured_system_instructions,
    build_codex_structured_user_prompt,
)


class CodexCLIBackend:
    """Codex CLI backend using `codex exec` in non-interactive JSON mode."""

    _TEXT_COMPLETION_INSTRUCTIONS = (
        "You are being used as a text-completion backend, not as a coding agent. "
        "Do not inspect the workspace, read files, run shell commands, edit files, "
        "or infer hidden tasks from the repository unless the prompt explicitly asks for that. "
        "Respond directly to the prompt content only."
    )

    def __init__(
        self,
        *,
        model: str | None = None,
        codex_bin: str = "codex",
        cd: str | None = None,
        sandbox: str = "read-only",
        profile: str | None = None,
        request_timeout: float = 300.0,
        skip_git_repo_check: bool = True,
        ephemeral: bool = True,
        config: dict[str, Any] | None = None,
        add_dirs: list[str] | None = None,
        extra_args: list[str] | None = None,
    ):
