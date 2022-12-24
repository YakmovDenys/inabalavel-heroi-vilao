from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol


class CampaignRepo(Protocol):
    def get(self, campaign_id: str): ...
    def cas_bump_row_version(self, campaign_id: str, expected_row_version: int) -> bool: ...


class PlayerRepo(Protocol):
    def get_by_campaign_actor(self, campaign_id: str, actor_id: str): ...
    def create(self, campaign_id: str, actor_id: str, state_json: str = "{}"): ...
    def list_by_campaign(self, campaign_id: str): ...


class TurnRepo(Protocol):
    def add(
        self,
        campaign_id: str,
        session_id: str | None,
        actor_id: str | None,
        kind: str,
        content: str,
        meta_json: str = "{}",
    ): ...
    def recent(self, campaign_id: str, limit: int): ...
