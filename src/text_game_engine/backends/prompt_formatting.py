from __future__ import annotations

import re

from .base import ChatMessage

_PROMPT_SECTION_RE = re.compile(r"^([A-Z][A-Z0-9_]+):(?:\s*(.*))?$")


def build_structured_system_instructions(
    *,
    base_instructions: str,
    system_prompt: str,
) -> str:
    parts: list[str] = []
    base = str(base_instructions or "").strip()
    if base:
        parts.append(base)
    parts.append(
        "<output_contract>\n"
        "- Follow the SYSTEM_INSTRUCTIONS block exactly.\n"
        "- Return only the answer requested by the prompt.\n"
        "- If the prompt requires a strict format, output only that format.\n"
        "</output_contract>"
    )
    parts.append(
        "<verbosity_controls>\n"
        "- Prefer concise, information-dense writing.\n"
