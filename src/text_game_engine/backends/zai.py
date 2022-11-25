from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from .base import ChatMessage, CompletionRequest, CompletionResult

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.z.ai/api/coding/paas/v4"
_DEFAULT_MODEL = "glm-5-turbo"
_OPENCODE_VERSION = "1.4.3"


class _RateLimited(Exception):
    """Raised when the ZAI endpoint returns 429."""


class ZAIBackend:
    """ZAI backend using the OpenAI-compatible coding endpoint.

    Sends standard ``/chat/completions`` requests via ``requests`` and
    supports early tool-call detection so that ``{"tool_call": ...}``
    payloads are returned as soon as the JSON object closes, without
    waiting for trailing thinking tokens.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        model: str = _DEFAULT_MODEL,
        thinking_enabled: bool = True,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._thinking_enabled = thinking_enabled

    # ------------------------------------------------------------------
    # ModelBackend protocol
    # ------------------------------------------------------------------

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        model = request.model or self._model
        messages = self._prepare_messages(request.messages)

        delay = 2.0
        max_delay = 120.0
        while True:
            try:
                stream = await asyncio.to_thread(
                    self._open_stream,
                    messages,
                    model=model,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
