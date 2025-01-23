# Source Material Authoring

This document defines how to format `.txt` attachments for `!game source-material`
and any standalone host built on `text-game-engine`.

## Why Format Matters

Source-material ingestion now uses staged format detection.

The engine samples the first chunk of the attachment and classifies the document as
one dominant format:

- `story`
- `rulebook`
- `generic`

That classification controls how the file is stored and how the model is expected to
use it later.
