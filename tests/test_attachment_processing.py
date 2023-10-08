from __future__ import annotations

import asyncio

from text_game_engine.core.attachments import (
    AttachmentProcessingConfig,
    AttachmentTextProcessor,
    extract_attachment_text,
)


class StubAttachment:
    def __init__(self, filename: str, data: bytes, size: int | None = None):
        self.filename = filename
        self._data = data
        self.size = len(data) if size is None else size

    async def read(self) -> bytes:
        return self._data


class StubCompletion:
    def __init__(self):
        self.calls: list[tuple[str, str, int, float]] = []

    async def complete(
        self,
        system_prompt: str,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        self.calls.append((system_prompt, prompt, max_tokens, temperature))
        if "Condense this summary" in system_prompt:
            return "condensed summary --COMPLETED SUMMARY--"
        return f"summary of {len(prompt)} chars --COMPLETED SUMMARY--"

