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
    OpenCodeBackend,
    OllamaBackend,
    build_backend,
    build_text_completion_port,
)
```

## Native Ollama

Use `OllamaBackend` when you want local model inference through a running Ollama daemon.

```python
from text_game_engine import BackendTextCompletionPort, OllamaBackend

backend = OllamaBackend(
    model="llama3.1",
    base_url="http://127.0.0.1:11434",
