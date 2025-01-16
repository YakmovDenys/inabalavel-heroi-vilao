# SDK Reference

This document lists the primary public APIs for `text-game-engine`.

## Top-Level Exports

```python
from text_game_engine import (
    BackendTextCompletionPort,
    GameEngine,
    GameEmulator,
    AttachmentProcessingConfig,
    AttachmentTextProcessor,
    ChatMessage,
    CompletionRequest,
    CompletionResult,
    OllamaBackend,
    build_backend,
    build_text_completion_port,
    extract_attachment_text,
    glm_token_count,
    TextCompletionPort,
    MemorySearchPort,
    TimerEffectsPort,
    IMDBLookupPort,
    MediaGenerationPort,
)
```

## Core Engine

Source: `src/text_game_engine/core/engine.py`

```python
GameEngine(
    uow_factory,
    llm,
    actor_resolver=None,
    clock=None,
    lease_ttl_seconds=600,
    max_conflict_retries=1,
)
```

Methods:

- `await resolve_turn(ResolveTurnInput, before_phase_c=None) -> ResolveTurnResult`
- `rewind_to_turn(campaign_id: str, target_turn_id: int) -> RewindResult`
- `filter_memory_hits_by_visibility(campaign_id: str, hits: list[dict]) -> list[dict]`

Important input/output dataclasses:

- `ResolveTurnInput`
- `ResolveTurnResult`
- `LLMTurnOutput`
- `TimerInstruction`
- `GiveItemInstruction`
- `TurnContext`
- `RewindResult`

Source: `src/text_game_engine/core/types.py`

## Game Emulator Facade

Source: `src/text_game_engine/game_emulator.py`

```python
GameEmulator(
    game_engine,
    session_factory,
