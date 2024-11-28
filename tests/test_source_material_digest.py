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
