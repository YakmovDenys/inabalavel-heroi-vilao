#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re

from text_game_engine.persistence.sqlalchemy import (
    build_engine,
    build_session_factory,
    create_schema,
)
from text_game_engine.persistence.sqlalchemy.models import Campaign


DEFAULT_SPEECH_STYLE = (
    "Uses concise, concrete sentences. Avoids grand speeches and flowery language. "
    "Asks direct questions only when needed and responds with clear intent."
)

