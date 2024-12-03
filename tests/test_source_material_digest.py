"""Tests for source material digest storage and retrieval."""

from __future__ import annotations

import sqlite3
import struct
import threading
from unittest.mock import MagicMock, patch

import numpy as np

from text_game_engine.core.source_material_memory import (
    EMBED_SOURCE_MINILM,
    EMBED_SOURCE_SNOWFLAKE,
    SourceMaterialMemory,
    _EMBED_DIM,
    _MAX_INPUT_CHARS,
    _SNOWFLAKE_QUERY_PREFIX,
    _embed,
)


def _fresh_conn():
    """Create a fresh in-memory connection for testing."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    from text_game_engine.core.source_material_memory import _SCHEMA_SQL
    conn.executescript(_SCHEMA_SQL)
    return conn


class TestDigestStorage:
    def setup_method(self):
        self._conn = _fresh_conn()
        self._patcher = patch.object(
            SourceMaterialMemory, "_get_conn", return_value=self._conn
