from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol


class CampaignRepo(Protocol):
    def get(self, campaign_id: str): ...
    def cas_bump_row_version(self, campaign_id: str, expected_row_version: int) -> bool: ...


class PlayerRepo(Protocol):
