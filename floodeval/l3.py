"""L3 (GEE workflow) execution, public checks and hidden grading (protocol v1.5 Sections 4 and 6).

A version is executed once in <version_dir>/work with the public task files and runner_io.py,
under a shared 20-minute deadline. Public checks inspect that run's result.json and rasters.
Hidden grading compares the same saved outputs with the frozen reference and CEMS labels.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from floodeval import metrics
from floodeval.checks import NO_CODE_FEEDBACK, CheckResult
from floodeval.sandbox import run_program
from floodeval.tasks import TaskPacket, evaluator_dir, load_task

NAMES = ("pre_water", "post_water", "flood")
DATES = ("pre", "post")


def _edges(task_json: dict) -> list[float]:
    h = task_json["histogram"]
    return [h["min"] + i * (h["max"] - h["min"]) / h["bins"] for i in range(h["bins"] + 1)]


def execute(task: TaskPacket, code: str, version_dir: Path, python: str | None = None):
    if task.meta.get("contract") is not None:
        from floodeval import l3_main
        return l3_main.execute(task, code, version_dir, python)
    work = Path(version_dir) / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    public = task.directory / "public"
    for item in public.iterdir():
        shutil.copy(item, work / item.name)
    shutil.copy(task.directory / "runner_io.py", work / "runner_io.py")
    deadline = time.time() + task.timeout_s
    execution = run_program(code, work, timeout_s=task.timeout_s + 30, python=python,
                            extra_env={"FLOODEVAL_DEADLINE": str(deadline)}, tail_chars=6000)
    return work, execution


def _read(path: Path):
    import rasterio

    with rasterio.open(path) as src:
        return src.read(1), src


def output_problems(work: Path, task_json: dict) -> tuple[list[str], dict]:
    """Public, model-visible contract checks on result.json and the three rasters."""
    if task_json.get("contract") is not None:
        from floodeval import l3_main
        return l3_main.output_problems(work, task_json)
    import rasterio

    problems: list[str] = []
    result_path = work / "result.json"
    if not result_path.exists():
        return ["result.json was not written"], {}
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"),
                            parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    except ValueError as error:
        return [f"result.json is not valid strict JSON: {error}"], {}
    required = {"task_id", "status", "pre", "post", "outputs"}
    if not isinstance(result, dict) or set(result) != required:
        problems.append(f"result.json must contain exactly the fields {sorted(required)}")
        if not isinstance(result, dict):
            return problems, {}
    edges = _edges(task_json)
    for date in DATES:
        d = result.get(date)
        if not isinstance(d, dict):
            problems.append(f"{date} must be an object")
            continue
        keys = {"status", "split_index", "threshold", "criterion", "histogram_counts"}
        if set(d) != keys:
            problems.append(f"{date} must contain exactly {sorted(keys)}")
        counts = d.get("histogram_counts")
        if not (isinstance(counts, list) and len(counts) == 256 and all(
                isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and c >= 0
                for c in counts)):
            problems.append(f"{date}.histogram_counts must be 256 finite non-negative numbers")
        if d.get("status") == "OK":
            s, t = d.get("split_index"), d.get("threshold")
            if not (isinstance(s, int) and 0 <= s <= 254 and isinstance(t, (int, float))
                    and abs(t - edges[s + 1]) <= 1e-12):
                problems.append(f"{date}: threshold must equal edge(split_index + 1)")
        elif d.get("status") == "NO_VALID_SPLIT":
            if any(d.get(k) is not None for k in ("split_index", "threshold", "criterion")):
                problems.append(f"{date}: split_index, threshold and criterion must be null")
        else:
            problems.append(f"{date}.status must be OK or NO_VALID_SPLIT")
    outputs = result.get("outputs") if isinstance(result.get("outputs"), dict) else {}
    if set(outputs) != set(NAMES):
        problems.append(f"outputs must map exactly {list(NAMES)} to receipts")
    if result.get("status") not in ("OK", "NO_VALID_SPLIT"):
        problems.append("status must be OK or NO_VALID_SPLIT")
    rasters = {}
    for name in NAMES:
        path = work / "outputs" / f"{name}.tif"
        receipt = outputs.get(name) if isinstance(outputs, dict) else None
        if not path.exists():
            problems.append(f"{name}.tif was not exported")
            continue
        if not (isinstance(receipt, dict) and receipt.get("status") == "completed"):
            problems.append(f"outputs.{name} is not a completed receipt")
        with rasterio.open(path) as src:
            grid_ok = ((src.width, src.height) == (task_json["width"], task_json["height"])
                       and np.allclose(tuple(src.transform)[:6], task_json["window_transform"])
                       and src.count == 1 and src.dtypes[0] == "uint8" and src.nodata == 255
                       and str(src.crs).upper().endswith("5070"))
            data = src.read(1)
        if not grid_ok:
            problems.append(f"{name}.tif does not match the frozen grid / dtype / NoData")
        bad = sorted(set(np.unique(data).tolist()) - {0, 1, 2, 255})
        if bad:
            problems.append(f"{name}.tif contains values outside {{0,1,2,255}}: {bad[:5]}")
        rasters[name] = data
    for date, name in (("pre", "pre_water"), ("post", "post_water")):
        if name in rasters and isinstance(result.get(date), dict) and result[date].get("status") == "OK":
            if not (rasters[name] == 0).any():
                problems.append(f"{name}.tif has no classified zeros (valid non-water pixels were lost)")
    return problems, {"result": result, "rasters": rasters}


def public_check(task: TaskPacket, code: str | None, version_dir: Path, python: str | None = None) -> CheckResult:
    if task.meta.get("contract") is not None:
        from floodeval import l3_main
        return l3_main.public_check(task, code, version_dir, python)
    if code is None:
        return CheckResult(False, False, NO_CODE_FEEDBACK, {"reason": "no_code"})
    work, execution = execute(task, code, version_dir, python)
    task_json = json.loads((task.directory / "public" / "task.json").read_text(encoding="utf-8"))
    lines = []
    if execution.timed_out:
        lines.append(f"Execution: timed out after {task.timeout_s:.0f} s")
    elif execution.returncode != 0:
        lines.append(f"Execution: exited with code {execution.returncode}")
    else:
        lines.append("Execution: completed")
    problems, _ = output_problems(work, task_json)
    passed = execution.ok and not problems
    lines.append("Public check results: " + ("PASS" if passed else "FAIL"))
    lines += [f"- {p}" for p in problems]
    if not execution.ok and execution.stderr_tail.strip():
        lines.append("stderr (tail):\n" + execution.stderr_tail[-3000:])
    feedback = "\n".join([f"Status: {'PASSED' if passed else 'FAILED'}", *lines])
    return CheckResult(passed, execution.ok, feedback,
                       {"execution": execution.to_dict(), "problems": problems})


def hidden_grade(task_id: str, code: str | None, version_dir: Path, python: str | None = None) -> dict[str, Any]:
    """Compare the saved outputs of this version with the frozen reference and CEMS labels."""
    if load_task(task_id).meta.get("contract") is not None:
        from floodeval import l3_main
        return l3_main.hidden_grade(task_id, code, version_dir, python)
    work = Path(version_dir) / "work"
    ev = evaluator_dir(task_id)
    task = load_task(task_id)
    task_json = json.loads((task.directory / "public" / "task.json").read_text(encoding="utf-8"))
    if code is None or not work.exists():
        return {"execution_ok": False, "strict_success": False, "reason": "no_code_or_not_run"}
    problems, got = output_problems(work, task_json)
    ref_dir = ev / "reference_outputs"
    ref_result = json.loads((ref_dir / "result.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"execution_ok": (work / "result.json").exists(), "public_problems": problems,
                           "checks": {}, "method_audit_passed": None}
    result = got.get("result", {})
    for date in DATES:
        mine, ref = result.get(date) or {}, ref_result[date]
        out["checks"][f"{date}_histogram_equal"] = mine.get("histogram_counts") == ref["histogram_counts"]
        out["checks"][f"{date}_split_equal"] = (mine.get("status") == ref["status"]
                                               and mine.get("split_index") == ref["split_index"])
        t = mine.get("threshold")
        out["checks"][f"{date}_threshold_equal"] = (
            (t is None and ref["threshold"] is None)
            or (isinstance(t, (int, float)) and ref["threshold"] is not None and abs(t - ref["threshold"]) <= 1e-12))
    agreement = {}
    for name in NAMES:
        ref_raster, _ = _read(ref_dir / f"{name}.tif")
        mine = got.get("rasters", {}).get(name)
        if mine is None or mine.shape != ref_raster.shape:
            out["checks"][f"{name}_raster_equal"] = False
            continue
        out["checks"][f"{name}_raster_equal"] = bool(np.array_equal(mine, ref_raster))
        domain = np.isin(ref_raster, (0, 1))
        agreement[name] = {"vs_reference": metrics.compare(np.where(mine == 255, 2, mine), ref_raster, domain),
                           "mismatch_pixels": int((mine != ref_raster).sum()),
                           "unknown_agreement": metrics.unknown_agreement(mine, ref_raster)}
    out["agreement"] = agreement
    labels_path = ev / "cems_labels_window.tif"
    flood = got.get("rasters", {}).get("flood")
    if flood is not None and labels_path.exists():
        labels, _ = _read(labels_path)
        ref_flood, _ = _read(ref_dir / "flood.tif")
        domain = (ref_flood != 255) & np.isin(labels, (0, 1))  # frozen C & R, independent of the prediction
        out["vs_cems"] = metrics.compare(np.where(flood == 255, 2, flood), labels, domain)
    out["automated_checks_passed"] = (not problems) and all(out["checks"].values())
    out["strict_success"] = bool(out["execution_ok"] and out["automated_checks_passed"])
    out["strict_success_note"] = "pending manual method audit (method_audit_passed)"
    return out
