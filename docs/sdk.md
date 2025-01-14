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

