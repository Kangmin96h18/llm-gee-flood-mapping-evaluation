"""Prompt construction. All conditions share the common instruction and task card.

P1 Direct:   card + direct output instruction.
P3 One-shot: card + one frozen demonstration (task-level demo file) + instruction.
Repair:      original user prompt + previous program + standardized feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from floodeval.records import sha256_text
from floodeval.tasks import ROOT, TaskPacket

PROMPT_DIR = ROOT / "prompts"
CONDITIONS = ("P1", "P3")


def _read(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


@dataclass
class Prompt:
    system: str
    user: str

    @property
    def sha256(self) -> str:
        return sha256_text(self.system + "\n\x00\n" + self.user)


def build_initial(task: TaskPacket, condition: str) -> Prompt:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown prompt condition {condition}")
    parts = [task.card.strip()]
    if condition == "P3":
        if not task.demo:
            raise ValueError(f"task {task.id} has no demonstration for P3")
        parts.append(_read("P3_header.md"))
        parts.append(task.demo.strip())
        parts.append(_read("P3_instruction.md"))
    else:
        parts.append(_read("P1_instruction.md"))
    return Prompt(system=_read("common.md"), user="\n\n".join(parts))


def build_repair(initial: Prompt, previous_code: str | None, feedback: str) -> Prompt:
    previous = previous_code if previous_code is not None else "(no code block was found)"
    user = "\n\n".join(
        [
            initial.user,
            "---",
            _read("repair.md"),
            "PREVIOUS PROGRAM:\n```python\n" + previous.rstrip() + "\n```",
            "STANDARDIZED EXECUTION FEEDBACK:\n" + feedback.strip(),
        ]
    )
    return Prompt(system=initial.system, user=user)


def template_hashes() -> dict[str, str]:
    return {p.name: sha256_text(p.read_text(encoding="utf-8")) for p in sorted(Path(PROMPT_DIR).glob("*.md"))}
