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
        self.stderr = stderr
        self.returncode = returncode
        self.calls: list[list[str]] = []

    async def _run_command(self, command: list[str]) -> tuple[int, str, str]:
        self.calls.append(list(command))
        return self.returncode, self.stdout, self.stderr


class RecordingClaudeCLIBackend(ClaudeCLIBackend):
    def __init__(self, *, stdout: str, stderr: str = "", returncode: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.calls: list[list[str]] = []

    async def _run_command(self, command: list[str]) -> tuple[int, str, str]:
        self.calls.append(list(command))
        return self.returncode, self.stdout, self.stderr


class RecordingOpenCodeBackend(OpenCodeCLIBackend):
    def __init__(self, *, stdout: str, stderr: str = "", returncode: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.calls: list[list[str]] = []

    async def _run_command(self, command: list[str]) -> tuple[int, str, str]:
        self.calls.append(list(command))
        return self.returncode, self.stdout, self.stderr
