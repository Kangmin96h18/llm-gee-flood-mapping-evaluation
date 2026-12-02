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


def validate_inputs(data):
    if not isinstance(data, dict):
        return None, None
    if "bin_edges" not in data or "counts" not in data:
        return None, None
    raw_edges = data["bin_edges"]
    raw_counts = data["counts"]
    if not isinstance(raw_edges, (list, tuple)) or not isinstance(raw_counts, (list, tuple)):
        return None, None
    try:
        edges = np.asarray(raw_edges, dtype=np.float64)
        counts = np.asarray(raw_counts, dtype=np.float64)
    except (ValueError, TypeError):
        return None, None

    if edges.ndim != 1 or counts.ndim != 1:
        return None, None
    B = counts.size
    if B < 1 or edges.size != B + 1:
        return None, None
    if not (np.all(np.isfinite(edges)) and np.all(np.isfinite(counts))):
        return None, None
    if np.any(counts < 0.0):
        return None, None
    if np.any(np.diff(edges) <= 0.0):
        return None, None
    return edges, counts


def kittler_threshold(edges, counts):
    B = counts.size
    if B < 2:
        return None

    total_count = float(np.sum(counts))
    if total_count <= 0.0:
        return None

    # Clarification: a class has zero (non-positive) variance exactly when fewer
    # than two of its bins have a positive count.
    pos_mask = counts > 0.0
    total_pos = int(np.sum(pos_mask))
    if total_pos < 4:
        # Since each class needs at least 2 bins with positive count, total needs >= 4
        return None

    x = 0.5 * (edges[:-1] + edges[1:])

    # Evaluate valid splits s = 0, ..., B - 2
    cum_pos = np.cumsum(pos_mask, dtype=np.int64)
    valid_s = []
    J_values = []

    for s in range(B - 1):
        pos0 = int(cum_pos[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = counts[: s + 1]
        x0 = x[: s + 1]
        w0 = float(np.sum(c0))
        if w0 <= 0.0:
            continue

        c1 = counts[s + 1 :]
        x1 = x[s + 1 :]
        w1 = float(np.sum(c1))
        if w1 <= 0.0:
            continue

        P0 = w0 / total_count
        P1 = w1 / total_count

        mu0 = float(np.sum(c0 * x0)) / w0
        mu1 = float(np.sum(c1 * x1)) / w1

        # Compute variance using two-pass centered formula for numerical stability
        var0 = float(np.sum(c0 * (x0 - mu0) ** 2)) / w0
        var1 = float(np.sum(c1 * (x1 - mu1) ** 2)) / w1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (
            1.0
            + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
            - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
        )
        if math.isfinite(J):
            valid_s.append(s)
            J_values.append(J)

    if not valid_s:
        return None

    J_min = min(J_values)
    tol = 1e-12
    for s, J in zip(valid_s, J_values):
        if J <= J_min + tol:
            return int(s), float(edges[s + 1]), float(J)

    return None


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result("INVALID_INPUT")
        return

    edges, counts = validate_inputs(data)
    if edges is None:
        write_result("INVALID_INPUT")
        return

    res = kittler_threshold(edges, counts)
    if res is None:
        write_result("NO_VALID_SPLIT")
    else:
        split_index, threshold, criterion = res
        write_result("OK", split_index, threshold, criterion)


if __name__ == "__main__":
    main()
