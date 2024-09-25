from __future__ import annotations

import asyncio

from text_game_engine.backends import (
    BackendTextCompletionPort,
    ChatMessage,
    CompletionRequest,
    OllamaBackend,
    build_backend,
    build_text_completion_port,
)


class RecordingOllamaBackend(OllamaBackend):
    def __init__(self, response_payload: dict, **kwargs):
        super().__init__(**kwargs)
        self.response_payload = response_payload
        self.calls: list[tuple[str, dict]] = []

    def _post_streaming(self, path: str, payload: dict) -> dict:
        self.calls.append((path, payload))
        return dict(self.response_payload)


class FakeStreamingResponse:
    def __init__(self, lines: list[bytes]):
