"""B13 six-key selection. No model calls or changes to existing code grading.

The reversible interpretation of multi-candidate practical ties uses the highest
remaining strict-success rate as group anchor, preventing transitive chaining.
An undefined deviation blocks ranking rather than silently omitting runs.
"""
from __future__ import annotations

from fractions import Fraction
import math


def _number(value, name, *, rate=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (rate and value > 1):
        raise ValueError(f"{name} is outside its permitted range")
    return value


def mean_abs_delta_f1(runs):
    """All runs contribute. Missing output loses its reference F1 value.

    NA in any required F1 leaves the mean NA; it is not dropped or replaced by 0.
    """
    values = []
    undefined = False
    for row in runs:
        available = row["output_available"]
        if not isinstance(available, bool):
            raise ValueError("output_available must be boolean")
        reference = row["reference_f1"]
        if reference is None:
            undefined = True
            continue
        _number(reference, "reference_f1")
        if not available:
            values.append(reference)
        elif row["run_f1"] is None:
            undefined = True
        else:
            values.append(abs(_number(row["run_f1"], "run_f1") - reference))
    return None if undefined or not values else math.fsum(values) / len(values)


def rank_models(candidates):
    """Return copied rows with ranks and explicit practical-tie group metadata.

    Keys: strict-success groups; mean absolute conservative-F1 deviation ascending;
    L1 pass rate descending; first-pass rate descending; cost ascending; ID ascending.
    Exact integer strict_successes and strict_runs are required. Display rates
    cannot determine an exact boundary. Exactly 1/20 is inclusive, without tolerance.
    """
    rows = [dict(row) for row in candidates]
    ids = set()
    rates = {}
    for row in rows:
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("candidate IDs must be nonempty unique strings")
        ids.add(identifier)
        successes, runs = row.get('strict_successes'), row.get('strict_runs')
        if type(successes) is not int or type(runs) is not int or runs <= 0 or not 0 <= successes <= runs:
            raise ValueError('strict_successes/strict_runs must be exact integer counts with 0 <= successes <= runs and runs > 0')
        rate = Fraction(successes, runs)
        if 'strict_success_rate' in row and _number(row['strict_success_rate'], 'strict_success_rate') != float(rate):
            raise ValueError('display strict_success_rate disagrees with exact counts')
        rates[identifier] = rate
        row['strict_success_rate'] = float(rate)
        for key in ("mean_abs_delta_f1", "l1_pass_rate", "first_pass_rate"):
            _number(row[key], key)
        _number(row["cost"], "cost", rate=False)
    rows.sort(key=lambda r: (-rates[r['id']], r["id"]))
    result = []
    group_number = 0
    while rows:
        group_number += 1
        anchor = rates[rows[0]['id']]
        group, remaining = [], []
        for row in rows:
            (group if anchor - rates[row['id']] <= Fraction(1, 20) else remaining).append(row)
        group.sort(key=lambda r: (r["mean_abs_delta_f1"], -r["l1_pass_rate"], -r["first_pass_rate"], r["cost"], r["id"]))
        for row in group:
            row.update(rank=len(result) + 1, practical_tie_group=group_number,
                       practical_tie_anchor=float(anchor), practical_tie_anchor_fraction=[anchor.numerator,anchor.denominator])
            result.append(row)
        rows = remaining
    return result
