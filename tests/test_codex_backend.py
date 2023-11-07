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
        super().__init__(**kwargs)
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.calls: list[tuple[list[str], str]] = []

    async def _run_exec_command(self, command: list[str], prompt: str) -> tuple[int, str, str]:
        self.calls.append((list(command), prompt))
        return self.returncode, self.stdout, self.stderr


def test_codex_backend_builds_exec_command_and_parses_jsonl_output():
    async def run_test():
        backend = RecordingCodexCLIBackend(
            stdout=(
                'Reading prompt from stdin...\n'
