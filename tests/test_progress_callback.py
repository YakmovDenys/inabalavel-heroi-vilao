"""Tests for the progress callback contract."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from text_game_engine.tool_aware_llm import _notify_progress


class TestNotifyProgress:
    """Verify _notify_progress handles sync/async callbacks and exceptions."""

    def test_async_callback_awaited(self):
        async def run():
            cb = AsyncMock()
            await _notify_progress(cb, "thinking", {"key": "val"})
