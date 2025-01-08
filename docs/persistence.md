# Persistence

`text-game-engine` includes a first-class SQL persistence layer.

## What Is Included

Source directory: `src/text_game_engine/persistence/sqlalchemy`

- Engine/session builders:
  - `build_engine(url)`
  - `build_session_factory(engine)`
  - `create_schema(engine)`
- Unit of work:
  - `SQLAlchemyUnitOfWork(session_factory)`
- ORM models:
  - `Campaign`, `Session`, `Actor`, `ActorExternalRef`, `Player`
  - `Turn`, `Snapshot`, `Timer`, `InflightTurn`
