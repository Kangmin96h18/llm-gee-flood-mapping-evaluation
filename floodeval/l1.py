"""L1 (numerical core) execution, public checks and hidden grading.

A generated program reads ``input.json`` and writes ``result.json`` with exactly
the fields status, split_index, threshold and criterion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from floodeval.checks import NO_CODE_FEEDBACK, CheckResult
from floodeval.sandbox import ExecResult, run_program
from floodeval.tasks import TaskPacket, evaluator_dir

STATUSES = ("OK", "NO_VALID_SPLIT", "INVALID_INPUT")
FIELDS = ("status", "split_index", "threshold", "criterion")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def schema_errors(result: Any, edges: list[float] | None = None) -> list[str]:
    """Contract violations of one result.json object (independent of correctness)."""
    if not isinstance(result, dict):
        return ["result.json must contain a JSON object"]
    errors = []
    keys = set(result)
    if keys != set(FIELDS):
        missing, extra = set(FIELDS) - keys, keys - set(FIELDS)
        if missing:
            errors.append(f"missing fields: {sorted(missing)}")
        if extra:
            errors.append(f"unexpected fields: {sorted(extra)}")
    status = result.get("status")
    if status not in STATUSES:
        errors.append(f"status must be one of {list(STATUSES)}, got {status!r}")
        return errors
    split, threshold, criterion = (result.get(k) for k in FIELDS[1:])
    if status == "OK":
        if not isinstance(split, int) or isinstance(split, bool) or split < 0:
            errors.append("split_index must be a non-negative integer when status is OK")
        if not _is_number(threshold):
            errors.append("threshold must be a finite number when status is OK")
        if not _is_number(criterion):
            errors.append("criterion must be a finite number when status is OK")
        if edges is not None and not errors:
            if split > len(edges) - 3:
                errors.append("split_index is outside the valid range 0..B-2")
            elif abs(threshold - edges[split + 1]) > 1e-12:
                errors.append("threshold must equal bin_edges[split_index + 1]")
    else:
        for name, value in zip(FIELDS[1:], (split, threshold, criterion)):
            if value is not None:
                errors.append(f"{name} must be null when status is {status}")
    return errors


def run_fixture(
    code: str, workdir: Path, fixture: dict[str, Any], timeout_s: float, python: str | None
) -> tuple[ExecResult, Any, str | None]:
    """Execute once on one input. Returns (execution, parsed result or None, read error)."""
    raw = fixture.get("input_raw")
    text = raw if raw is not None else json.dumps(fixture["input"], allow_nan=False)
    execution = run_program(code, workdir, inputs={"input.json": text}, timeout_s=timeout_s, python=python)
    output = Path(workdir) / "result.json"
    if not execution.ok:
        return execution, None, None
    if not output.exists():
        return execution, None, "result.json was not written"
    try:
        return execution, json.loads(output.read_text(encoding="utf-8"), parse_constant=_reject), None
    except (ValueError, UnicodeDecodeError) as error:
        return execution, None, f"result.json is not valid strict JSON: {error}"


class _Budget:
    """Shared execution-time budget for all runs of one version."""

    def __init__(self, total_s: float):
        self.remaining = float(total_s)

    def run(self, code, workdir, fixture, python):
        if self.remaining <= 0:
            return ExecResult(None, True, 0.0, "", "time budget exhausted before this check"), None, None
        execution, result, error = run_fixture(code, workdir, fixture, self.remaining, python)
        self.remaining -= execution.duration_s
        return execution, result, error


def _reject(token: str):
    raise ValueError(f"non-standard JSON constant {token}")


def compare(result: Any, expected: dict[str, Any], tolerance: dict[str, float]) -> list[str]:
    problems = []
    if result.get("status") != expected["status"]:
        return [f"expected status {expected['status']}, got {result.get('status')!r}"]
    if expected["status"] == "OK":
        if result.get("split_index") != expected["split_index"]:
            problems.append(
                f"expected split_index {expected['split_index']}, got {result.get('split_index')!r}"
            )
        if "threshold" in expected and not (
            _is_number(result.get("threshold"))
            and abs(result["threshold"] - expected["threshold"]) <= tolerance.get("threshold", 1e-12)
        ):
            problems.append(f"expected threshold {expected['threshold']}, got {result.get('threshold')!r}")
        if "criterion" in expected and not (
            _is_number(result.get("criterion"))
            and abs(result["criterion"] - expected["criterion"]) <= tolerance.get("criterion", 1e-9)
        ):
            problems.append("criterion differs from the expected value")
    return problems


class _KittlerContract:
    """Original Kittler behaviour, unchanged."""

    @staticmethod
    def schema_errors(result, data):
        return schema_errors(result, data.get("bin_edges") if data else None)

    @staticmethod
    def compare(result, expected, tolerance):
        return compare(result, expected, tolerance)


def contract_for(name: str | None):
    if name in (None, "kittler"):
        return _KittlerContract
    from floodeval.l1_contracts import CONTRACTS
    return CONTRACTS[name]


def _execution_line(execution: ExecResult, timeout_s: float) -> str:
    if execution.timed_out:
        return f"timed out after {timeout_s:.0f} s"
    if execution.returncode != 0:
        return f"exited with code {execution.returncode}"
    return "completed"


def public_check(task: TaskPacket, code: str | None, version_dir: Path, python: str | None = None) -> CheckResult:
    if code is None:
        return CheckResult(False, False, NO_CODE_FEEDBACK, {"reason": "no_code"})
    lines, details, all_pass, exec_ok = [], [], True, True
    stderr_shown = False
    budget = _Budget(task.timeout_s)  # v1.5: total execution time per version across checks
    contract = contract_for(task.meta.get("contract"))
    for check in task.public_checks:
        workdir = Path(version_dir) / "public" / check["name"]
        execution, result, read_error = budget.run(code, workdir, check, python)
        problems: list[str] = []
        if not execution.ok:
            exec_ok = False
            problems.append(f"execution {_execution_line(execution, task.timeout_s)}")
        elif read_error:
            problems.append(read_error)
        else:
            problems += contract.schema_errors(result, check.get("input"))
            if not problems:
                problems += contract.compare(result, check["expect"], {"threshold": 1e-12})
        passed = not problems
        all_pass &= passed
        details.append({"name": check["name"], "passed": passed, "problems": problems,
                        "execution": execution.to_dict()})
        lines.append(f"- {check['name']} ({check['description']}): {'PASS' if passed else 'FAIL'}")
        lines += [f"    {p}" for p in problems]
        if not execution.ok and not stderr_shown and execution.stderr_tail.strip():
            lines.append("    stderr (tail):\n" + _indent(execution.stderr_tail[-2500:], 6))
            stderr_shown = True
    feedback = "\n".join(
        [f"Status: {'PASSED' if all_pass else 'FAILED'}", "Public check results:", *lines]
    )
    return CheckResult(all_pass, exec_ok, feedback, {"checks": details})


def _indent(text: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + line for line in text.rstrip().splitlines())


def hidden_grade(task_id: str, code: str | None, version_dir: Path, python: str | None = None,
                 timeout_s: float = 60.0) -> dict[str, Any]:
    """Offline grading on evaluator-only fixtures. Never fed back to the model."""
    spec = json.loads((evaluator_dir(task_id) / "hidden_tests.json").read_text(encoding="utf-8"))
    tolerance = spec["tolerance"]
    contract = contract_for(spec.get("contract"))
    if code is None:
        return {"execution_ok": False, "strict_success": False, "reason": "no_code", "fixtures": []}
    rows = []
    algorithmic_budget, robustness_budget = _Budget(timeout_s), _Budget(timeout_s)
    for fixture in spec["fixtures"]:
        workdir = Path(version_dir) / "hidden" / fixture["name"]
        budget = algorithmic_budget if fixture["category"] == "algorithmic" else robustness_budget
        execution, result, read_error = budget.run(code, workdir, fixture, python)
        problems = []
        if not execution.ok:
            problems.append(f"execution {_execution_line(execution, timeout_s)}")
        elif read_error:
            problems.append(read_error)
        else:
            data = fixture["input"] if fixture["category"] == "algorithmic" else None
            problems += contract.schema_errors(result, data)
            if not problems:
                problems += contract.compare(result, fixture["expected"], tolerance)
        rows.append({"name": fixture["name"], "category": fixture["category"],
                     "passed": not problems, "problems": problems,
                     "execution_ok": execution.ok})
    algorithmic = [r for r in rows if r["category"] == "algorithmic"]
    invalid = [r for r in rows if r["category"] == "invalid_input"]
    return {
        "execution_ok": all(r["execution_ok"] for r in algorithmic),
        "algorithmic_passed": sum(r["passed"] for r in algorithmic),
        "algorithmic_total": len(algorithmic),
        "strict_success": bool(algorithmic) and all(r["passed"] for r in algorithmic),
        "invalid_input_passed": sum(r["passed"] for r in invalid),
        "invalid_input_total": len(invalid),
        "fixtures": rows,
    }
