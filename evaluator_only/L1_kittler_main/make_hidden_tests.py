"""Build hidden_tests.json for L1_kittler and cross-check two independent references.

Run from the repository root:  python evaluator_only/L1_kittler/make_hidden_tests.py
The script fails loudly if references A and B disagree on any fixture.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A, B = _load("reference_a_numpy"), _load("reference_b_python")


def gaussian_counts(edges, components, scale):
    """Deterministic histogram from a Gaussian mixture, rounded to integers."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        x = (lo + hi) / 2
        density = sum(w * math.exp(-0.5 * ((x - m) / sd) ** 2) / sd for w, m, sd in components)
        out.append(float(round(density * scale * (hi - lo))))
    return out


def linspace(lo, hi, n_bins):
    step = (hi - lo) / n_bins
    return [lo + i * step for i in range(n_bins)] + [hi]


def otsu_split(edges, counts):
    x = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    total, best = sum(counts), None
    for s in range(len(counts) - 1):
        n0 = sum(counts[: s + 1]); n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = sum(c * v for c, v in zip(counts[: s + 1], x)) / n0
        m1 = sum(c * v for c, v in zip(counts[s + 1 :], x[s + 1 :])) / n1
        score = n0 * n1 * (m0 - m1) ** 2
        if best is None or score > best[0]:
            best = (score, s)
    return None if best is None else best[1]


def fixtures():
    e64 = linspace(-30.0, 0.0, 64)
    e256 = linspace(-40.0, 10.0, 256)
    ordinary = gaussian_counts(e64, [(0.3, -20, 2.0), (0.7, -9, 2.5)], 20000)
    items = [
        ("ordinary_bimodal", "two well-separated modes", e64, ordinary),
        ("unbalanced_5pct", "water mode about 5%",
         e64, gaussian_counts(e64, [(0.05, -21, 1.8), (0.95, -10, 2.8)], 50000)),
        ("unbalanced_1pct", "water mode about 1%",
         e64, gaussian_counts(e64, [(0.01, -22, 1.5), (0.99, -9, 2.6)], 200000)),
        ("sar_256_bins", "SAR-like dB histogram, 256 bins on [-40, 10)",
         e256, gaussian_counts(e256, [(0.18, -19.5, 2.2), (0.82, -8.5, 3.0)], 100000)),
        ("all_zero", "all counts zero", e64[:9], [0.0] * 8),
        ("single_bin", "B = 1", [0.0, 1.0], [5.0]),
        ("two_bins", "B = 2, each class has one bin", [0.0, 1.0, 2.0], [3.0, 7.0]),
        ("two_spikes", "two isolated spikes; every split has a zero-variance class",
         [0, 1, 2, 3, 4, 5, 6], [0.0, 5.0, 0.0, 0.0, 7.0, 0.0]),
        ("sparse_spikes", "four isolated spikes with 0.1-spaced centres (floating-point variance trap)",
         [0.0, 0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.6, 0.7],
         [3.0, 0.0, 3.0, 0.0, 3.0, 0.0, 3.0]),
        ("nonuniform_bins", "bins of unequal width",
         [-30, -25, -22, -20, -18, -16, -14, -12, -10, -8, -5, 0],
         [40.0, 90.0, 160.0, 120.0, 60.0, 80.0, 210.0, 380.0, 300.0, 150.0, 30.0]),
        ("count_scaling", "ordinary_bimodal counts multiplied by 1000", e64, [c * 1000 for c in ordinary]),
        ("fractional_counts", "non-integer counts", e64, [c * 0.37 + 0.125 for c in ordinary]),
    ]
    # Exact tie: a symmetric trimodal histogram has mirrored minima.
    items.append(("exact_tie", "symmetric histogram with two equal minima; smallest split wins",
                  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                  [6.0, 9.0, 2.0, 1.0, 3.0, 1.0, 2.0, 9.0, 6.0]))
    return items


def discriminating(n_needed=2):
    """Deterministic search for histograms where Kittler and Otsu select different splits."""
    found, e = [], linspace(-30.0, 0.0, 40)
    for k in range(1, 400):
        w = 0.08 + (k % 17) * 0.02
        comps = [(w, -21 + (k % 5), 1.2 + (k % 3) * 0.6), (1 - w, -9 - (k % 4), 3.5 + (k % 7) * 0.5)]
        counts = gaussian_counts(e, comps, 30000)
        ka = A.solve({"bin_edges": e, "counts": counts})
        if ka["status"] == "OK" and otsu_split(e, counts) != ka["split_index"]:
            found.append((f"kittler_not_otsu_{len(found) + 1}",
                          "Kittler and Otsu select different splits", e, counts))
            if len(found) == n_needed:
                return found
    raise RuntimeError("no discriminating fixture found")


def main():
    rows, problems = [], []
    for name, description, edges, counts in fixtures() + discriminating():
        data = {"bin_edges": list(edges), "counts": list(counts)}
        a, b = A.solve(data), B.solve(data)
        if a["status"] != b["status"] or a["split_index"] != b["split_index"]:
            problems.append(f"{name}: A={a} B={b}")
        elif a["status"] == "OK" and abs(a["criterion"] - b["criterion"]) > 1e-9:
            problems.append(f"{name}: criterion A={a['criterion']} B={b['criterion']}")
        expected = {"status": a["status"]}
        if a["status"] == "OK":
            expected.update(split_index=a["split_index"], threshold=a["threshold"], criterion=a["criterion"])
        rows.append({"name": name, "category": "algorithmic", "description": description,
                     "input": data, "expected": expected,
                     "otsu_split_for_reference": otsu_split(edges, counts)})
    tie = next(r for r in rows if r["name"] == "exact_tie")
    if tie["expected"]["status"] != "OK":
        problems.append("exact_tie did not produce a valid split")
    rows += [
        {"name": "invalid_length_mismatch", "category": "invalid_input",
         "description": "len(bin_edges) != len(counts) + 1",
         "input": {"bin_edges": [0, 1, 2], "counts": [1, 2, 3]}, "expected": {"status": "INVALID_INPUT"}},
        {"name": "invalid_negative_count", "category": "invalid_input",
         "description": "a negative count",
         "input": {"bin_edges": [0, 1, 2, 3], "counts": [4, -1, 5]}, "expected": {"status": "INVALID_INPUT"}},
    ]
    for row in rows[-2:]:
        if A.solve(row["input"])["status"] != "INVALID_INPUT" or B.solve(row["input"])["status"] != "INVALID_INPUT":
            problems.append(f"{row['name']}: references do not return INVALID_INPUT")
    if problems:
        print("REFERENCE DISAGREEMENT:\n" + "\n".join(problems))
        sys.exit(1)
    out = {
        "task_id": "L1_kittler",
        "tolerance": {"threshold": 1e-12, "criterion": 1e-9},
        "verified_by": ["reference_a_numpy.py", "reference_b_python.py"],
        "fixtures": rows,
    }
    (HERE / "hidden_tests.json").write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    for r in rows:
        exp = r["expected"]
        print(f"{r['name']:<26} {exp['status']:<15} split={exp.get('split_index')} "
              f"otsu={r.get('otsu_split_for_reference')}")
    print(f"OK: {len(rows)} fixtures written; references A and B agree.")


if __name__ == "__main__":
    main()
