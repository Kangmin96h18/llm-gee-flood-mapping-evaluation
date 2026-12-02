"""Print an initial formal prompt or rerun the published numerical fixtures.

Run from any directory with Python 3.10+. Numerical programs can import NumPy.
The request output contains the system/user messages, tools and output-token cap.
All inputs come from the public archive. No model or Earth Engine calls are made.
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floodeval import l1
from floodeval.main_prompts import build
from floodeval.tasks import load_task


COLLECTIONS = ("round_a", "round_b", "round_c", "robustness_harris")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_run(collection, name):
    folder = ROOT / "runs" / collection
    with (folder / "results.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["run_id"] == name:
                return folder, row
    raise ValueError(f"Run {name!r} is absent from runs/{collection}/results.csv")


def prompt_envelope(collection, row):
    if collection in ("round_a", "round_b"):
        prepared = build(load_task(row["task_id"]), row["condition"])
        return {"messages": prepared["messages"], "tools": prepared["tools"],
                "max_tokens": prepared["budget"]["call_output_tokens"]}
    if collection == "round_c":
        name = row["condition"]
        folder = ROOT / "prompts/round_c"
    else:
        name = row["card_id"] + "_" + row["combination_role"]
        folder = ROOT / "prompts/robustness_harris"
    prepared = read_json(folder / f"{name}.json")
    return {field: prepared.get(field) for field in ("messages", "tools", "max_tokens")}


def replay_numerical(folder, row, version_number):
    if row.get("level") != "L1":
        raise ValueError("grade-l1 requires a Round A or B numerical task (level L1).")
    summary = read_json(folder / "summaries" / (row["run_id"] + ".json"))
    index = summary["final_version"] if version_number is None else version_number
    version = next((v for v in summary["version_evidence"] if v["index"] == index), None)
    if version is None:
        raise ValueError(f"No archived version {index!r} for {row['run_id']}.")
    result = {"run_id": row["run_id"], "task": row["task_id"], "version": index,
              "program": version.get("program"), "recorded_status": version["status"]}
    if index == summary["final_version"]:
        final = summary["final_adjudication"]
        result["archived_final_adjudication"] = {field: final.get(field) for field in
                                              ("phase_1_pass", "phase_2_pass", "strict_success")}
    if not version.get("program"):
        result["replay"] = "No program was extracted for this version."
        return result, 0
    file = folder / version["program"]
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != version["archived_sha256"]:
        raise ValueError("The program differs from the archived public digest.")
    code = raw.decode("utf-8")
    task = load_task(row["task_id"])
    # l1.public_check and hidden_grade run the program on the registered JSON
    # inputs in independent temporary subdirectories. Neither receives labels,
    # map assets, a network client or a method-review decision.
    with tempfile.TemporaryDirectory(prefix="formal-numerical-") as tmp:
        public = l1.public_check(task, code, Path(tmp))
        hidden = l1.hidden_grade(task.id, code, Path(tmp), timeout_s=task.timeout_s)
    recorded = version["original_automated_evidence"]
    keys = ("algorithmic_passed", "algorithmic_total", "invalid_input_passed", "invalid_input_total")
    actual = {"public_passed": public.passed, **{key: hidden[key] for key in keys}}
    expected = {"public_passed": version["public_passed"], **{key: recorded[key] for key in keys}}

    def fixture_statuses(items):
        return {item["name"]: (item["category"], item["passed"], item["execution_ok"]) for item in items}

    fixtures_match = fixture_statuses(hidden["fixtures"]) == fixture_statuses(recorded["fixtures"])
    matches = actual == expected and fixtures_match
    result.update(recomputed=actual, archived=expected, fixture_outcomes_match=fixtures_match,
                  matches_archived_version=matches,
                  failed_fixtures=[s["name"] for s in hidden["fixtures"] if not s["passed"]])
    return result, 0 if matches else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prompt = sub.add_parser("prompt", help="reconstruct a registered initial model-visible request")
    grade = sub.add_parser("grade-l1", help="execute one archived program against its numerical fixtures")
    prompt.add_argument("collection", choices=COLLECTIONS)
    grade.add_argument("collection", choices=COLLECTIONS[:2])
    grade.add_argument("--version", type=int, help="zero-based version; defaults to the adjudicated final version")
    for command in (prompt, grade):
        command.add_argument("run_id", help="exact run_id in the collection's results.csv")
        command.add_argument("--output", type=Path, help="write a new UTF-8 JSON file (default: stdout)")
    args = parser.parse_args()
    try:
        folder, row = find_run(args.collection, args.run_id)
        if args.action == "prompt":
            result, status = prompt_envelope(args.collection, row), 0
        else:
            result, status = replay_numerical(folder, row, args.version)
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        else:
            sys.stdout.buffer.write(text.encode("utf-8"))
        return status
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
