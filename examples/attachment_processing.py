from __future__ import annotations

import asyncio

from text_game_engine.core.attachments import (
    AttachmentProcessingConfig,
    AttachmentTextProcessor,
    extract_attachment_text,
)


class InMemoryAttachment:
    def __init__(self, filename: str, data: bytes):
        self.filename = filename
        self._data = data
        self.size = len(data)

    async def read(self) -> bytes:
        return self._data


class StubCompletion:
    async def complete(
        self,
        system_prompt: str,
        prompt: str,
        *,
        max_tokens: int,
