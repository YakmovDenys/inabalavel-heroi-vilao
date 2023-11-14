# Contributing

PRs welcome. Run the suite before pushing:

```
pip install -e .[dev]
pytest tests/ -o addopts=""
```

Ground rules:

1. One logical change per PR.
2. New persistence paths need a `migrations/` script - schema is additive only.
3. Backend adapters must stay behind `backends/base.py`; no engine imports.
4. Prompts are parity-tested: wording changes belong with their parity tests.
