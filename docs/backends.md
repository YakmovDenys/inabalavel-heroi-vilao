# Backends

`text-game-engine` now includes a backend layer for host-facing text generation integrations.

The first built-in provider is native Ollama over `/api/chat`, not the OpenAI compatibility layer.

## Public API

```python
from text_game_engine import (
    BackendTextCompletionPort,
    ClaudeCLIBackend,
    CodexCLIBackend,
    GeminiCLIBackend,
