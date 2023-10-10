from __future__ import annotations

import asyncio

from text_game_engine.backends import (
    BackendTextCompletionPort,
    ChatMessage,
    ClaudeCLIBackend,
    CompletionRequest,
    GeminiCLIBackend,
    OpenCodeCLIBackend,
    OpenCodeBackend,
    build_backend,
)


class RecordingGeminiCLIBackend(GeminiCLIBackend):
    def __init__(self, *, stdout: str, stderr: str = "", returncode: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.stdout = stdout
