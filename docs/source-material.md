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

Practical rule: one attachment should contain one dominant format. Do not mix
story/setup prose and rulebook facts in the same file if you want reliable results.

## First-Chunk Rule

Format detection is driven by the first chunk of the file, not by a later appendix.

That means:

- Start the file with content that clearly matches the format you want.
- Do not put a long prose preamble in front of a rulebook.
- Do not put pages of rulebook keys in front of a story/setup prompt.
- If you have both kinds of material, split them into separate attachments.

## Supported Formats

## `story`

Use this for narrative or setup-prompt style material:

- prose scenes
- scripted dialogue
- sectioned campaign briefs
- story-generator prompts
- encounter/style guides written as paragraphs or bullet lists

Typical shape:

```text
HAPPY TAVERN 2.0 - STORY GENERATOR PROMPT

Genre: sex-comedy
Format: endless sitcom

PLAYER CHARACTER:
...
