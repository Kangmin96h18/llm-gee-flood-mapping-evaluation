"""Task packets (model-visible) and evaluator-only material, kept in separate trees.

tasks/<task_id>/task.json        model-visible metadata, card, demo, public checks
evaluator_only/<task_id>/...     hidden tests and references; never copied to runs
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from floodeval.records import sha256_file

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TaskPacket:
    id: str
    level: str
    directory: Path
    meta: dict[str, Any]

    @property
    def card(self) -> str:
        return (self.directory / self.meta["card"]).read_text(encoding="utf-8")

    @property
    def demo(self) -> str | None:
        name = self.meta.get("demo")
        return (self.directory / name).read_text(encoding="utf-8") if name else None

    @property
    def timeout_s(self) -> float:
        return float(self.meta["timeout_s"])

    @property
    def public_checks(self) -> list[dict[str, Any]]:
        path = self.directory / self.meta["public_checks"]
        return json.loads(path.read_text(encoding="utf-8"))["checks"]

    def hashes(self) -> dict[str, str]:
        return {
            str(p.relative_to(self.directory)): sha256_file(p)
            for p in sorted(self.directory.rglob("*"))
            if p.is_file()
        }


def load_task(task_id: str, root: Path = ROOT) -> TaskPacket:
    directory = root / "tasks" / task_id
    meta = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    if meta["id"] != task_id:
        raise ValueError("task.json id does not match its directory")
    return TaskPacket(id=task_id, level=meta["level"], directory=directory, meta=meta)


def evaluator_dir(task_id: str, root: Path = ROOT) -> Path:
    return root / "evaluator_only" / task_id
