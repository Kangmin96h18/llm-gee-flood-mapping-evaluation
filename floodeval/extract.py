"""Fixed code-block parser. The same rule applies to every model and condition.

Rule: take the first fenced block labelled ``python`` (or ``py``); if there is
none, take the first unlabelled fenced block; otherwise there is no code.
The number of fenced blocks found is recorded so multi-block answers are visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE = re.compile(r"^```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


@dataclass
class Extraction:
    code: str | None
    blocks_found: int
    rule: str  # "python", "unlabelled", "none"


def extract_code(text: str) -> Extraction:
    blocks = [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text or "")]
    for label, body in blocks:
        if label in ("python", "py", "python3"):
            return Extraction(body.rstrip() + "\n", len(blocks), "python")
    for label, body in blocks:
        if label == "":
            return Extraction(body.rstrip() + "\n", len(blocks), "unlabelled")
    return Extraction(None, len(blocks), "none")
