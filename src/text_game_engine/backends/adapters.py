from __future__ import annotations

import logging

from .base import ChatMessage, CompletionRequest, ModelBackend

logger = logging.getLogger(__name__)


class BackendTextCompletionPort:
    """Adapt a backend-level chat client onto the emulator completion port."""

    def __init__(self, backend: ModelBackend, *, model: str | None = None):
        self._backend = backend
        self._model = model

    async def complete(
        self,
        system_prompt: str,
        prompt: str,
        *,
        temperature: float = 0.8,
        max_tokens: int = 2048,
    ) -> str | None:
