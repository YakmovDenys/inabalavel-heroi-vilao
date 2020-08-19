from __future__ import annotations

import json
import re
from typing import Any

from .ports import ActorResolverPort
from .types import GiveItemInstruction

RESERVED_CAMPAIGN_STATE_KEYS = frozenset({
    "game_backend_config",
})

