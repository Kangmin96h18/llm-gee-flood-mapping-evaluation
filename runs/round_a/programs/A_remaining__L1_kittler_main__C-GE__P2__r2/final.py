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
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not isinstance(data, dict):
        write_result("INVALID_INPUT")
        return

    if "bin_edges" not in data or "counts" not in data:
        write_result("INVALID_INPUT")
        return

    raw_edges = data["bin_edges"]
    raw_counts = data["counts"]

    if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
        write_result("INVALID_INPUT")
        return

    B = len(raw_counts)
    if B < 1 or len(raw_edges) != B + 1:
        write_result("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in raw_edges) or not all(
        is_valid_number(c) for c in raw_counts
    ):
        write_result("INVALID_INPUT")
        return

    bin_edges = np.array(raw_edges, dtype=np.float64)
    counts = np.array(raw_counts, dtype=np.float64)

    if np.any(np.diff(bin_edges) <= 0) or np.any(counts < 0):
        write_result("INVALID_INPUT")
        return

    total_count = float(np.sum(counts))
    if total_count <= 0.0 or B < 2:
        write_result("NO_VALID_SPLIT")
        return

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    pos_mask = counts > 0.0
    cum_pos = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(cum_pos[-1])

    if total_pos < 4:
        write_result("NO_VALID_SPLIT")
        return

    valid_splits = []
    valid_J = []

    for s in range(B - 1):
        pos0 = int(cum_pos[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = counts[: s + 1]
        x0 = centers[: s + 1]
        c1 = counts[s + 1 :]
        x1 = centers[s + 1 :]

        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        P0 = w0 / total_count
        P1 = w1 / total_count

        mu0 = float(np.sum(c0 * x0)) / w0
        mu1 = float(np.sum(c1 * x1)) / w1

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
            valid_splits.append(s)
            valid_J.append(J)

    if not valid_splits:
        write_result("NO_VALID_SPLIT")
        return

    J_min = min(valid_J)
    selected_idx = 0
    for idx, J_val in enumerate(valid_J):
        if J_val <= J_min + 1e-12:
            selected_idx = idx
            break

    best_s = int(valid_splits[selected_idx])
    best_J = float(valid_J[selected_idx])
    threshold = float(bin_edges[best_s + 1])

    write_result("OK", split_index=best_s, threshold=threshold, criterion=best_J)


if __name__ == "__main__":
    main()
