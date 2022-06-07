from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from .base import ChatMessage, CompletionRequest, CompletionResult

logger = logging.getLogger(__name__)

_RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _reasoning_log_level() -> int:
    """Resolve the log level for dumping the Ollama reasoning chain.

    Defaults to DEBUG (quiet). Set OLLAMA_LOG_REASONING to a level name
    (e.g. ``INFO``, ``WARNING``) or an integer to make it visible under
    host log configs that filter DEBUG.
    """
    raw = os.environ.get("OLLAMA_LOG_REASONING")
    if not raw:
        return logging.DEBUG
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    if raw in ("1", "true", "yes", "on"):
        return logging.INFO
    resolved = logging.getLevelName(raw.upper())
    return resolved if isinstance(resolved, int) else logging.DEBUG


class OllamaBackend:
    """Native Ollama chat backend using `/api/chat`."""

    _RESERVED_PROVIDER_FIELDS = {"model", "messages", "stream", "options"}

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str = "http://127.0.0.1:11434",
        request_timeout: float = 300.0,
        keep_alive: str | None = None,
        options: dict[str, Any] | None = None,
