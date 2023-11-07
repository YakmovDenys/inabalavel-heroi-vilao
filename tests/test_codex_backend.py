from __future__ import annotations

import asyncio

from text_game_engine.backends import (
    BackendTextCompletionPort,
    ChatMessage,
    CodexCLIBackend,
    CompletionRequest,
    build_backend,
)


class RecordingCodexCLIBackend(CodexCLIBackend):
    def __init__(self, *, stdout: str, stderr: str = "", returncode: int = 0, **kwargs):
