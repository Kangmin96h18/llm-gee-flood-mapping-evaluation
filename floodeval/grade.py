"""Offline hidden grading of every saved version, then a per-trajectory summary CSV.

The initial version gives the no-feedback result and the terminal version the
feedback-assisted result. Earlier versions are never selected by hidden score.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from floodeval import l1, l3
from floodeval.records import write_json

HIDDEN = {"L1": l1.hidden_grade, "L2": l3.hidden_grade, "L3": l3.hidden_grade}

SUMMARY_FIELDS = [
    "trajectory", "task_id", "level", "model_id", "condition", "repeat", "outcome",
    "n_versions", "initial_public_passed", "final_public_passed",
    "initial_strict_success", "final_strict_success",
    "initial_algorithmic_passed", "final_algorithmic_passed", "algorithmic_total",
    "final_invalid_input_passed", "invalid_input_total",
    "input_tokens", "output_tokens", "cost_usd", "llm_latency_s",
    "final_flood_mismatch_vs_reference", "final_flood_f1_vs_reference",
    "final_precision_vs_cems", "final_recall_vs_cems", "final_f1_vs_cems", "final_coverage_vs_cems",
]


def _l3_fields(grade: dict | None) -> dict:
    if not grade or "agreement" not in grade:
        return {}
    flood = grade["agreement"].get("flood", {})
    cems = grade.get("vs_cems") or {}
    return {
        "final_flood_mismatch_vs_reference": flood.get("mismatch_pixels"),
        "final_flood_f1_vs_reference": (flood.get("vs_reference") or {}).get("f1"),
        "final_precision_vs_cems": cems.get("precision"),
        "final_recall_vs_cems": cems.get("recall"),
        "final_f1_vs_cems": cems.get("f1"),
        "final_coverage_vs_cems": cems.get("classified_coverage"),
    }


def grade_run(run_dir: Path, python: str | None = None, log=print) -> Path:
    run_dir = Path(run_dir)
    rows = []
    for directory in sorted((run_dir / "trajectories").iterdir()):
        path = directory / "trajectory.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        grader = HIDDEN[record["level"]]
        grades = []
        for version in record["versions"]:
            code_path = directory / f"v{version['index']}" / "code.py"
            code = code_path.read_text(encoding="utf-8") if code_path.exists() else None
            if "llm" not in version:  # provider/infrastructure failure: nothing to grade
                grades.append(None)
                continue
            grades.append(grader(record["task_id"], code, directory / f"v{version['index']}", python))
        write_json(directory / "hidden_grades.json", grades)
        graded = [g for g in grades if g is not None]
        first, last = (graded[0], graded[-1]) if graded else (None, None)
        usage = [v["llm"] for v in record["versions"] if "llm" in v]
        costs = [v.get("cost_usd") for v in record["versions"] if "llm" in v]
        rows.append({
            "trajectory": directory.name,
            "task_id": record["task_id"], "level": record["level"], "model_id": record["model_id"],
            "condition": record["condition"], "repeat": record["repeat"], "outcome": record["outcome"],
            "n_versions": record["n_versions"],
            "initial_public_passed": record["versions"][0].get("public_passed"),
            "final_public_passed": record["versions"][-1].get("public_passed"),
            "initial_strict_success": first and first["strict_success"],
            "final_strict_success": last and last["strict_success"],
            "initial_algorithmic_passed": first and first.get("algorithmic_passed"),
            "final_algorithmic_passed": last and last.get("algorithmic_passed"),
            "algorithmic_total": last and last.get("algorithmic_total"),
            "final_invalid_input_passed": last and last.get("invalid_input_passed"),
            "invalid_input_total": last and last.get("invalid_input_total"),
            "input_tokens": sum(u.get("input_tokens") or 0 for u in usage),
            "output_tokens": sum(u.get("output_tokens") or 0 for u in usage),
            "cost_usd": None if any(c is None for c in costs) else round(sum(costs), 6),
            "llm_latency_s": round(sum(u.get("latency_s") or 0 for u in usage), 3),
            **_l3_fields(last),
        })
        log(f"graded {directory.name}: final strict success = {rows[-1]['final_strict_success']}")
    out = run_dir / "summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return out
