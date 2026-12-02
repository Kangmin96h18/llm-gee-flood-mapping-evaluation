import json
import math
from pathlib import Path
import numpy as np


def write_result(status, split_index=None, threshold=None, criterion=None):
    result = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def main():
    try:
        raw = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not isinstance(raw, dict) or "bin_edges" not in raw or "counts" not in raw:
        write_result("INVALID_INPUT")
        return

    bin_edges_raw = raw["bin_edges"]
    counts_raw = raw["counts"]

    if not isinstance(bin_edges_raw, list) or not isinstance(counts_raw, list):
        write_result("INVALID_INPUT")
        return

    B = len(counts_raw)
    if B < 1 or len(bin_edges_raw) != B + 1:
        write_result("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in bin_edges_raw) or not all(
        is_valid_number(c) for c in counts_raw
    ):
        write_result("INVALID_INPUT")
        return

    edges = np.array(bin_edges_raw, dtype=np.float64)
    counts = np.array(counts_raw, dtype=np.float64)

    if np.any(np.diff(edges) <= 0) or np.any(counts < 0):
        write_result("INVALID_INPUT")
        return

    pos_indices = np.flatnonzero(counts > 0)
    if len(pos_indices) < 4:
        write_result("NO_VALID_SPLIT")
        return

    centers = 0.5 * (edges[:-1] + edges[1:])
    total_count = float(np.sum(counts))
    if not (total_count > 0.0 and math.isfinite(total_count)):
        write_result("NO_VALID_SPLIT")
        return

    s_start = int(pos_indices[1])
    s_end = int(pos_indices[-2]) - 1
    if s_start > s_end:
        write_result("NO_VALID_SPLIT")
        return

    valid_splits = []
    j_values = []

    for s in range(s_start, s_end + 1):
        c0 = counts[: s + 1]
        x0 = centers[: s + 1]
        w0 = float(np.sum(c0))

        c1 = counts[s + 1 :]
        x1 = centers[s + 1 :]
        w1 = float(np.sum(c1))

        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total_count
        p1 = w1 / total_count

        mu0 = float(np.sum(c0 * x0)) / w0
        mu1 = float(np.sum(c1 * x1)) / w1

        var0 = float(np.sum(c0 * (x0 - mu0) ** 2)) / w0
        var1 = float(np.sum(c1 * (x1 - mu1) ** 2)) / w1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j):
            valid_splits.append(s)
            j_values.append(j)

    if not valid_splits:
        write_result("NO_VALID_SPLIT")
        return

    j_min = min(j_values)
    chosen_idx = None
    for idx, j in enumerate(j_values):
        if j <= j_min + 1e-12:
            chosen_idx = idx
            break

    s_best = int(valid_splits[chosen_idx])
    threshold = float(edges[s_best + 1])
    criterion = float(j_values[chosen_idx])

    write_result("OK", s_best, threshold, criterion)


if __name__ == "__main__":
    main()
