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
        temperature: float,
    ) -> str:
        if "Condense this summary" in system_prompt:
            return "Condensed campaign notes with key names and events. --COMPLETED SUMMARY--"
        first = prompt.strip().splitlines()[0][:120]
        return f"Summary: {first} --COMPLETED SUMMARY--"


async def main() -> None:
    raw_text = (
