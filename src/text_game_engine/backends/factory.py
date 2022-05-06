from __future__ import annotations

from typing import Any

from .adapters import BackendTextCompletionPort
from .base import ModelBackend
from .claude_cli import ClaudeCLIBackend
from .codex_cli import CodexCLIBackend
from .gemini_cli import GeminiCLIBackend
from .opencode_cli import OpenCodeCLIBackend
from .ollama import OllamaBackend
from .zai import ZAIBackend

