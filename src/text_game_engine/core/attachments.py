from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional, Protocol, Sequence

from .tokens import glm_token_count


class AttachmentLike(Protocol):
    filename: str | None
    size: int | None

    async def read(self) -> bytes:
        ...


class TextCompletionPort(Protocol):
    async def complete(
        self,
        system_prompt: str,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
    ) -> str | None:
        ...


ProgressCallback = Callable[[str], Awaitable[None] | None]


@dataclass(frozen=True)
class AttachmentProcessingConfig:
    attachment_max_bytes: int = 500_000
    attachment_chunk_tokens: int = 50_000
    attachment_model_ctx_tokens: int = 200_000
    attachment_prompt_overhead_tokens: int = 6_000
    attachment_response_reserve_tokens: int = 90_000
    attachment_summary_max_tokens: int = 90_000
    attachment_max_parallel: int = 4
    attachment_guard_token: str = "--COMPLETED SUMMARY--"
    attachment_max_chunks: int = 8


async def extract_attachment_text(
    attachments: Sequence[AttachmentLike] | None,
    *,
    config: AttachmentProcessingConfig | None = None,
    logger: logging.Logger | None = None,
) -> Optional[str]:
    """Return text from first ``.txt`` attachment, error string, or ``None``.

    Returns ``ERROR:File too large (...)`` on size violation to preserve
    existing call-site behavior from the original Game emulator.
    """
    cfg = config or AttachmentProcessingConfig()
    log = logger or logging.getLogger(__name__)
    if not attachments:
        return None

    txt_att = None
    for att in attachments:
        if att.filename and att.filename.lower().endswith(".txt"):
            txt_att = att
            break
    if txt_att is None:
