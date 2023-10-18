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


def test_gemini_backend_parses_json_and_wraps_system_prompt():
    async def run_test():
        backend = RecordingGeminiCLIBackend(
            stdout='noise\n{"response":"GEMINI-OK","stats":{"models":{"gemini":{"tokens":{"prompt":10,"candidates":2,"total":12,"thoughts":1,"tool":0}}}}}',
            model="gemini-2.5-flash",
        )
        result = await backend.complete(
            CompletionRequest(
                messages=[
                    ChatMessage(role="system", content="Be terse."),
                    ChatMessage(role="user", content="Say ok."),
                ]
            )
        )
