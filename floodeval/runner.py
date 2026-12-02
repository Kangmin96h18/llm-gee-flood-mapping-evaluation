"""Run a whole plan: every model x prompt x task x repeat, in a seeded random order.

Completed trajectories (trajectory.json present) are skipped, so an interrupted
run can be resumed. A run refuses to resume if the frozen inputs changed.
"""

from __future__ import annotations

import json
import platform
import random
import sys
from pathlib import Path
from typing import Callable

from floodeval import __version__, l1, l3
from floodeval.llm import LLMClient, ModelSpec
from floodeval.prompts import template_hashes
from floodeval.records import append_jsonl, now_iso, sha256_text, write_json
from floodeval.tasks import ROOT, load_task
from floodeval.trajectory import TrajectoryConfig, run_trajectory

PUBLIC_CHECKS = {"L1": l1.public_check, "L2": l3.public_check, "L3": l3.public_check}


def _freeze(plan: dict, models: dict[str, ModelSpec]) -> dict:
    tasks = {task_id: load_task(task_id).hashes() for task_id in plan["tasks"]}
    source = {
        p.name: sha256_text(p.read_text(encoding="utf-8"))
        for p in sorted((ROOT / "floodeval").glob("*.py"))
    }
    used = {m: models[m].__dict__ for m in plan["models"]}
    frozen = {"plan": plan, "models": used, "tasks": tasks, "prompts": template_hashes(),
              "harness_source": source, "harness_version": __version__}
    frozen["sha256"] = sha256_text(json.dumps(frozen, sort_keys=True))
    return frozen


def run_plan(
    plan: dict,
    models: dict[str, ModelSpec],
    *,
    runs_root: Path = ROOT / "runs",
    client_factory: Callable[[ModelSpec], LLMClient] = LLMClient,
    log: Callable[[str], None] = print,
) -> Path:
    missing = [m for m in plan["models"] if m not in models]
    if missing:
        raise ValueError(f"models not registered: {missing}")
    run_dir = Path(runs_root) / plan["run_name"]
    frozen = _freeze(plan, models)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["frozen"]["sha256"] != frozen["sha256"]:
            raise RuntimeError(
                "Frozen inputs changed since this run started. Use a new run_name "
                "(and document a protocol amendment) instead of resuming."
            )
    else:
        write_json(manifest_path, {
            "created_at": now_iso(),
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "executable": plan.get("python") or sys.executable},
            "frozen": frozen,
        })
    cells = [
        (m, p, t, r)
        for m in plan["models"]
        for p in plan["prompts"]
        for t in plan["tasks"]
        for r in range(1, plan["repeats"] + 1)
    ]
    random.Random(plan["order_seed"]).shuffle(cells)
    config = TrajectoryConfig(
        max_repairs=plan["max_repairs"],
        feedback_max_chars=plan["feedback_max_chars"],
        python=plan.get("python"),
    )
    clients: dict[str, LLMClient] = {}
    for order, (model_id, condition, task_id, repeat) in enumerate(cells, start=1):
        directory = run_dir / "trajectories" / f"{task_id}__{model_id}__{condition}__r{repeat}"
        if (directory / "trajectory.json").exists():
            continue
        task = load_task(task_id)
        if model_id not in clients:
            clients[model_id] = client_factory(models[model_id])
        identity = {"run_name": plan["run_name"], "order": order, "model_id": model_id,
                    "condition": condition, "task_id": task_id, "level": task.level,
                    "repeat": repeat}
        log(f"[{order}/{len(cells)}] {task_id} {model_id} {condition} r{repeat}")
        record = run_trajectory(clients[model_id], task, condition, directory,
                                PUBLIC_CHECKS[task.level], config, identity)
        append_jsonl(run_dir / "events.jsonl", {"at": now_iso(), "trajectory": directory.name,
                                                "outcome": record["outcome"]})
        log(f"    -> {record['outcome']} after {record['n_versions']} version(s)")
    return run_dir
