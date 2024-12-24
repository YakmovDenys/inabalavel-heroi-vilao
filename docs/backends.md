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
    keep_alive="30m",
    think=False,
    options={
        "num_ctx": 32768,
    },
)

completion_port = BackendTextCompletionPort(backend)
```

The adapter exposes the existing `TextCompletionPort` shape used by `GameEmulator`, attachment summarization, setup classification, map generation, and related helper calls.

`OllamaBackend` sends `think=False` by default because Ollama enables thinking by default for supported thinking models. Pass `think=True` to collect native `message.thinking` traces, or pass a supported string level such as `"low"` through either `OllamaBackend(think="low")` or per-request `provider_options={"think": "low"}`.

## Codex CLI

Use `CodexCLIBackend` when you want emulator completions to run through a locally installed `codex` CLI.
