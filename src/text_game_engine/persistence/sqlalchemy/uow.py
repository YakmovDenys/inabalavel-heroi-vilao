from __future__ import annotations

from sqlalchemy.orm import Session, sessionmaker

from .repos import (
    CampaignRepo,
    InflightTurnRepo,
    OutboxRepo,
    PlayerRepo,
    SnapshotRepo,
    TimerRepo,
    TurnRepo,
)


class SQLAlchemyUnitOfWork:
    def __init__(self, session_factory: sessionmaker[Session]):
        self._session_factory = session_factory
        self.session: Session | None = None

    def __enter__(self) -> "SQLAlchemyUnitOfWork":
        self.session = self._session_factory()
