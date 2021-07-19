from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class TimerInstruction:
    delay_seconds: int
    event_text: str
    interruptible: bool = True
    interrupt_action: Optional[str] = None
