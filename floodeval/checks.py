"""Common result type for public (model-visible) checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CheckResult:
    passed: bool  # all public checks passed
    execution_ok: bool  # every public run exited normally within the limit
    feedback: str  # standardized text returned to the model on failure
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


NO_CODE_FEEDBACK = (
    "Status: FAILED\n"
    "Execution: not run\n"
    "Reason: no Python code block was found in the response. "
    "Return the complete program in one ```python code block."
)
