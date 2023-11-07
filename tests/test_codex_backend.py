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
                '{"type":"thread.started","thread_id":"abc"}\n'
                '{"type":"turn.started"}\n'
                '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"Hello from Codex"}}\n'
                '{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":5,"output_tokens":7}}\n'
            ),
            model="gpt-5-codex",
            cd="/tmp",
            sandbox="read-only",
            config={"model_reasoning_effort": "low"},
            add_dirs=["/tmp/shared"],
        )
        result = await backend.complete(
            CompletionRequest(
                messages=[
                    ChatMessage(role="system", content="You are terse."),
                    ChatMessage(role="user", content="Say hello."),
                ]
            )
        )
        assert result.text == "Hello from Codex"
        assert result.finish_reason == "stop"
        assert result.usage == {
            "input_tokens": 12,
            "cached_input_tokens": 5,
            "output_tokens": 7,
            "total_tokens": 19,
        }
        command, prompt = backend.calls[0]
        assert command[:4] == ["codex", "exec", "--json", "-s"]
        assert "read-only" in command
        assert "--ephemeral" in command
        assert "--skip-git-repo-check" in command
        assert ["-C", "/tmp"] == command[command.index("-C") : command.index("-C") + 2]
