"""Generation -> execution -> standardized feedback -> repair (at most N repairs).

Stopping rule (protocol v1.5, Section 5): stop when execution and public checks
pass, or after two repair generations are exhausted. Hidden tests
are never run here; they are scored offline after the trajectory ends.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from floodeval.checks import CheckResult
from floodeval.extract import extract_code
from floodeval.llm import LLMClient, LLMError
from floodeval.prompts import Prompt, build_initial, build_repair
from floodeval.records import now_iso, sha256_text, write_json
from floodeval.tasks import TaskPacket

PublicCheck = Callable[[TaskPacket, "str | None", Path, "str | None"], CheckResult]


@dataclass
class TrajectoryConfig:
    max_repairs: int = 2
    feedback_max_chars: int = 8000  # roughly the 2,000-token feedback cap
    python: str | None = None  # interpreter used to run generated code


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 40] + "\n...[feedback truncated]..."


def _save_prompt(directory: Path, prompt: Prompt) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "prompt_system.txt").write_text(prompt.system, encoding="utf-8")
    (directory / "prompt_user.txt").write_text(prompt.user, encoding="utf-8")


def run_trajectory(
    client: LLMClient,
    task: TaskPacket,
    condition: str,
    directory: Path,
    public_check: PublicCheck,
    config: TrajectoryConfig,
    identity: dict,
) -> dict:
    directory = Path(directory)
    initial = build_initial(task, condition)
    prompt = initial
    versions: list[dict] = []
    outcome = None
    previous_code: str | None = None
    started = now_iso()
    for index in range(config.max_repairs + 1):
        version_dir = directory / f"v{index}"
        _save_prompt(version_dir, prompt)
        try:
            response = client.generate(prompt.system, prompt.user)
        except LLMError as error:
            outcome = "infrastructure_failure" if error.transient else "provider_error"
            versions.append({"index": index, "error": str(error)[:2000], "status": error.status,
                             "prompt_sha256": prompt.sha256})
            break
        (version_dir / "response.txt").write_text(response.text, encoding="utf-8")
        extraction = extract_code(response.text)
        if extraction.code is not None:
            (version_dir / "code.py").write_text(extraction.code, encoding="utf-8")
        check = public_check(task, extraction.code, version_dir, config.python)
        versions.append(
            {
                "index": index,
                "kind": "initial" if index == 0 else "repair",
                "prompt_sha256": prompt.sha256,
                "code_sha256": sha256_text(extraction.code) if extraction.code else None,
                "extraction": {"rule": extraction.rule, "blocks_found": extraction.blocks_found},
                "llm": response.to_dict(),
                "cost_usd": response.cost(client.spec),
                "public_passed": check.passed,
                "public_execution_ok": check.execution_ok,
                "feedback": None if check.passed else check.feedback,
                "public_details": check.details,
            }
        )
        if check.passed:
            outcome = "public_checks_passed"
            break
        if index == config.max_repairs:
            outcome = "repair_budget_exhausted"
            break
        previous_code = extraction.code
        prompt = build_repair(initial, extraction.code, _truncate(check.feedback, config.feedback_max_chars))
    record = {
        **identity,
        "started_at": started,
        "finished_at": now_iso(),
        "outcome": outcome,
        "initial_prompt_sha256": initial.sha256,
        "n_versions": len(versions),
        "versions": versions,
    }
    write_json(directory / "trajectory.json", record)
    return record
