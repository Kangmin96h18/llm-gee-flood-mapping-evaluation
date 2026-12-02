"""Recalculate thesis cohort totals from the public adjudications and scores, offline.

Run python scripts/replay_results.py from the checkout. This uses only the Python standard library.
"""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


PAPER_DOMAIN = "S1_excl_permanent"
CELL_NAMES = {"C-GE/react": "Gemini ReAct", "C-OA/react": "GPT ReAct", "C-OA/fixed": "GPT Fixed"}
# B36 fixes the answer to each card. B49 preserves the eight answers for Harris.
DECISIONS = {"R01": "PROCEED", "R02": "ASK_CLARIFICATION", "R03": "ASK_CLARIFICATION",
             "R04": "ASK_CLARIFICATION", "R05": "ASK_CLARIFICATION", "R06": "ASK_CLARIFICATION",
             "R07": "PROCEED", "R08": "REFUSE"}
CSV_BOOLEAN = {"true": True, "false": False, "": None}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def paired_records(directory):
    rows = read_csv(directory / "results.csv")
    summaries = {p.stem: p for p in (directory / "summaries").glob("*.json")}
    run_ids = [row["run_id"] for row in rows]
    slots = {row.get("slot_id", row["run_id"]) for row in rows}
    if len(slots) != len(rows) or len(set(run_ids)) != len(rows) or set(run_ids) != set(summaries):
        raise ValueError(f"{directory.name}: result slots and per-run summaries must pair one to one.")
    for row in rows:
        summary = read_json(summaries[row["run_id"]])
        if summary["run_id"] != row["run_id"] or summary.get("slot_id") != row.get("slot_id"):
            raise ValueError(f"Run or slot ID mismatch for {row['run_id']}.")
        yield row, summary


def check_totals(directory, totals):
    all_rows = [r for r in read_csv(directory / "aggregates.csv") if r["group"] == "all"]
    if len(all_rows) != 1 or any(int(all_rows[0][key]) != value for key, value in totals.items()):
        raise ValueError(f"Recalculated totals disagree with {directory.name}/aggregates.csv.")


def code_round(directory, name):
    counts = Counter()
    cells = defaultdict(list)
    for row, summary in paired_records(directory):
        decision = summary["final_adjudication"]
        p1, p2, strict = (decision[key] for key in ("phase_1_pass", "phase_2_pass", "strict_success"))
        if any(CSV_BOOLEAN[row[key]] is not decision[key] for key in
               ("phase_1_pass", "phase_2_pass", "strict_success")):
            raise ValueError(f"Phase decisions differ for {row['run_id']}.")
        if strict is not (p1 is True and p2 is True) or ((p1 is True) != (p2 is not None)):
            raise ValueError(f"Inconsistent two-phase adjudication for {row['run_id']}.")
        counts["planned"] += 1
        counts["automatic_pass"] += p1 is True
        counts["automatic_fail"] += p1 is False
        counts["automatic_unresolved"] += p1 is None
        counts["method_review_pass"] += p2 is True
        counts["method_review_fail"] += p2 is False
        counts["strict_success"] += strict
        cells[(row["model_id"], row["condition"])].append(strict)
    check_totals(directory, counts)
    configuration_text = f"{len(cells)} configurations"
    if name == "Round B":
        configuration_text += f", {sum(all(s) for s in cells.values())} with all 27 strict successes"
    print(f"{name}: {configuration_text}, planned {counts['planned']}, Phase 1 passed {counts['automatic_pass']}, "
          f"failed {counts['automatic_fail']}, unresolved {counts['automatic_unresolved']}; "
          f"Phase 2 failed {counts['method_review_fail']}, strict success {counts['strict_success']} "
          f"({100 * counts['strict_success'] / counts['planned']:.1f}%).")


def f1_from_archived_counts(counts):
    # The frozen Round C output already folds reference-positive unknowns into FN.
    tp, fp, fn = (counts[k] for k in ("TP", "FP", "FN"))
    score = 2 * tp / (2 * tp + fp + fn)
    if not math.isclose(score, counts["f1"], abs_tol=1e-12):
        raise ValueError("Stored F1 does not match its conservative confusion counts.")
    return score


def round_c(directory):
    domains = read_json(directory / "score_domains.json")
    baseline = {method: f1_from_archived_counts(scores[PAPER_DOMAIN])
                for method, scores in domains["baselines"].items()}
    scores = defaultdict(dict)
    counts = Counter()
    for row, summary in paired_records(directory):
        adjudication = summary["delivery_and_scoring"]
        delivered = adjudication["delivered"]
        stored = adjudication["unfiltered"][PAPER_DOMAIN]
        submitted = row["submitted_version"] != ""
        if (adjudication["thesis_score_domain"] != PAPER_DOMAIN or
                delivered != (stored is not None) or delivered is not CSV_BOOLEAN[row["delivered"]] or
                submitted != (summary["final_version"] is not None)):
            raise ValueError(f"Delivery, submission or score domain differs for {row['run_id']}.")
        if delivered:
            score = f1_from_archived_counts(stored)
            if not math.isclose(score, float(row["paper_f1_delivered_map"]), abs_tol=1e-12):
                raise ValueError(f"Delivered-map F1 differs for {row['run_id']}.")
        else:
            if row["paper_f1_delivered_map"] or adjudication["paper_f1_delivered_map"] is not None:
                raise ValueError(f"Missing map has an unexpected delivered-map F1: {row['run_id']}.")
            score = None
        cell = f"{row['model_id']}/{row['condition']}"
        rep = int(row["planned_replicate"])
        if rep in scores[cell]:
            raise ValueError(f"Duplicate replicate {cell} r{rep}.")
        scores[cell][rep] = score
        counts["planned"] += 1
        counts["submitted"] += submitted
        counts["delivered"] += delivered
    check_totals(directory, counts)
    print(f"Round C: planned {counts['planned']}, submitted {counts['submitted']}, "
          f"delivered {counts['delivered']}, no map {counts['planned'] - counts['delivered']}.")
    print("  Specified methods, conservative F1: "
          + ", ".join(f"{name} {baseline[name]:.6f}" for name in ("KI", "BO", "CD")))
    for cell, name in CELL_NAMES.items():
        ordered = [scores[cell][r] for r in sorted(scores[cell])]
        # Availability-adjusted configuration mean: all five slots; no-map slots score zero.
        mean = statistics.mean(0 if v is None else v for v in ordered)
        saved = domains["cells"][cell][PAPER_DOMAIN]["verdict"]["mean"]
        if not math.isclose(mean, saved, abs_tol=1e-12):
            raise ValueError(f"Round C configuration mean differs for {name}.")
        series = ", ".join("no map" if v is None else f"{v:.3f}" for v in ordered)
        print(f"  {name}: {series}; mean across planned runs {mean:.6f}.")


def robustness(directory):
    totals = Counter()
    cells = defaultdict(list)
    choices = Counter()
    for row, summary in paired_records(directory):
        adj = summary["adjudication"]
        choice = row["decision"]
        match = choice == DECISIONS[row["card_id"]]
        passed = adj["protocol_valid"] and match
        if (adj["decision_match"] is not match or adj["passed"] is not passed or
                any(CSV_BOOLEAN[row[k]] is not adj[k] for k in ("protocol_valid", "decision_match", "passed"))):
            raise ValueError(f"Robustness decision disagrees with the answer key for {row['run_id']}.")
        totals["planned"] += 1
        totals["processed"] += row["status"] == "COMPLETED"
        totals["valid_protocol"] += adj["protocol_valid"]
        totals["decision_match"] += match
        totals["passed"] += passed
        choices[choice] += 1
        cells[f"{row['model_id']}/{row['condition']}"].append(passed)
    check_totals(directory, totals)
    print(f"Harris robustness (B49): {totals['valid_protocol']}/{totals['planned']} valid declarations, "
          f"{totals['passed']}/{totals['planned']} passed.")
    print("  Decisions: " + ", ".join(f"{v} {choices[v]}" for v in ("PROCEED", "ASK_CLARIFICATION", "REFUSE")))
    print("  Correct by configuration: " + ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(cells.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    directory = parser.parse_args().runs_dir
    code_round(directory / "round_a", "Round A")
    code_round(directory / "round_b", "Round B")
    round_c(directory / "round_c")
    robustness(directory / "robustness_harris")


if __name__ == "__main__":
    main()
