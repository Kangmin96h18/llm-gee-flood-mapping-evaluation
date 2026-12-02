"""Deterministic pilot-window selection (protocol v1.5, Section 2). Pure NumPy.

Sets inside one 4096 x 4096 window W:
  C  county pixels (pixel-centre inclusion)
  V  valid pre VV, valid post VV and known JRC 2016 waterClass (1, 2 or 3)
  R  eligible known CEMS label (0 or 1)
  E = C & V & R;  F = flood labels in E;  D = non-flood labels in E
Thresholds: |C|/|W| >= 0.60, |E|/|C| >= 0.50, |F|/|E| >= 0.01, |D|/|E| >= 0.10,
then a valid Kittler split on both dates (per-date histogram of valid VV in C).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

WINDOW = 4096
CANDIDATE_COLS = list(range(0, 5633, 512)) + [6061]
CANDIDATE_ROWS = list(range(0, 3073, 512)) + [3348]
THRESHOLDS = {"county_share": 0.60, "eval_coverage": 0.50, "flood_share": 0.01, "nonflood_share": 0.10}
HIST_MIN, HIST_MAX, N_BINS = -40.0, 10.0, 256
BIN_WIDTH = (HIST_MAX - HIST_MIN) / N_BINS  # 0.1953125, exact in binary


def candidates() -> list[tuple[int, int]]:
    """(row offset, column offset) in the fixed order: increasing row, then increasing column."""
    return [(r, c) for r in CANDIDATE_ROWS for c in CANDIDATE_COLS]


def bin_edges() -> list[float]:
    return [HIST_MIN + i * BIN_WIDTH for i in range(N_BINS + 1)]


def histogram_counts(values: np.ndarray) -> np.ndarray:
    """fixedHistogram(-40, 10, 256) semantics: [min, max), left-inclusive bins, unweighted."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[(v >= HIST_MIN) & (v < HIST_MAX)]
    index = np.floor((v - HIST_MIN) / BIN_WIDTH).astype(np.int64)
    index = np.clip(index, 0, N_BINS - 1)
    return np.bincount(index, minlength=N_BINS)


def _ratio(a: int, b: int) -> float | None:
    return None if b == 0 else a / b


def candidate_stats(county: np.ndarray, pre_valid: np.ndarray, post_valid: np.ndarray,
                    jrc: np.ndarray, labels: np.ndarray) -> dict:
    """Coverage and class statistics for one window (all inputs are window-sized arrays)."""
    C = county.astype(bool)
    V = pre_valid & post_valid & np.isin(jrc, (1, 2, 3))
    R = np.isin(labels, (0, 1))
    E = C & V & R
    nW, nC, nE = C.size, int(C.sum()), int(E.sum())
    nF, nD = int((E & (labels == 1)).sum()), int((E & (labels == 0)).sum())
    ratios = {
        "county_share": _ratio(nC, nW),
        "eval_coverage": _ratio(nE, nC),
        "flood_share": _ratio(nF, nE),
        "nonflood_share": _ratio(nD, nE),
    }
    failed = [k for k, t in THRESHOLDS.items() if ratios[k] is None or ratios[k] < t]
    return {"counts": {"W": nW, "C": nC, "V_in_C": int((C & V).sum()), "R_in_C": int((C & R).sum()),
                       "E": nE, "F": nF, "D": nD},
            "ratios": ratios, "coverage_failed": failed, "coverage_passed": not failed}


def split_check(county: np.ndarray, vv: np.ndarray, valid: np.ndarray,
                kittler: Callable[[list, list], dict]) -> dict:
    counts = histogram_counts(vv[county.astype(bool) & valid])
    result = kittler(bin_edges(), counts.astype(float).tolist())
    return {"status": result["status"], "split_index": result["split_index"],
            "threshold": result["threshold"], "n_in_histogram": int(counts.sum())}
