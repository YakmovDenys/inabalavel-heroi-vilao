from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

PHASE_RESEARCH = "research"
