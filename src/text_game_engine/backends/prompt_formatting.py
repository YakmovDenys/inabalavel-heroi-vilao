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
        "- Avoid repeating the user's request.\n"
        "</verbosity_controls>"
    )
    parts.append(
        "<tool_boundary>\n"
        "- This call is a text-completion request, not an autonomous coding task.\n"
        "- Do not claim to inspect files, run commands, or use tools unless the prompt explicitly requires it.\n"
        "</tool_boundary>"
    )
    prompt = str(system_prompt or "").strip()
    lower_prompt = prompt.lower()
    if prompt and (
        "json" in lower_prompt
        or "reasoning" in lower_prompt
        or "first key" in lower_prompt
    ):
        parts.append(
