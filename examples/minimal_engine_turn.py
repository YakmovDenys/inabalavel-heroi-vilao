from __future__ import annotations

import asyncio
import json

from text_game_engine.core.engine import GameEngine
from text_game_engine.core.types import LLMTurnOutput, ResolveTurnInput
from text_game_engine.persistence.sqlalchemy import (
    SQLAlchemyUnitOfWork,
    build_engine,
