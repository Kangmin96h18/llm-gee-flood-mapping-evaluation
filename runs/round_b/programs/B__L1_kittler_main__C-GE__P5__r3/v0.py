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
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


def validate_input(data):
    if not isinstance(data, dict):
        return False
    if "bin_edges" not in data or "counts" not in data:
        return False
    bin_edges = data["bin_edges"]
    counts = data["counts"]
    if not isinstance(bin_edges, (list, tuple)) or not isinstance(counts, (list, tuple)):
        return False
    B = len(counts)
    if B < 1 or len(bin_edges) != B + 1:
        return False
    for x in bin_edges:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return False
    for i in range(B):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c < 0:
            return False
    return True


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not validate_input(data):
        write_result("INVALID_INPUT")
        return

    edges = np.asarray(data["bin_edges"], dtype=np.float64)
    counts = np.asarray(data["counts"], dtype=np.float64)
    B = len(counts)

    if B < 4:
        write_result("NO_VALID_SPLIT")
        return

    total_count = float(np.sum(counts))
    if total_count <= 0.0:
        write_result("NO_VALID_SPLIT")
        return

    centers = 0.5 * (edges[:-1] + edges[1:])
    pos_mask = counts > 0.0
    cum_pos = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(cum_pos[-1])

    if total_pos < 4:
        write_result("NO_VALID_SPLIT")
        return

    valid_s = []
    J_vals = []

    for s in range(B - 1):
        pos0 = int(cum_pos[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = counts[: s + 1]
        x0 = centers[: s + 1]
        w0 = float(np.sum(c0))

        c1 = counts[s + 1 :]
        x1 = centers[s + 1 :]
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
            valid_s.append(s)
            J_vals.append(J)

    if not valid_s:
        write_result("NO_VALID_SPLIT")
        return

    j_min = min(J_vals)
    chosen_idx = None
    for idx, j_val in enumerate(J_vals):
        if j_val <= j_min + 1e-12:
            chosen_idx = idx
            break

    s_best = int(valid_s[chosen_idx])
    threshold = float(edges[s_best + 1])
    criterion = float(J_vals[chosen_idx])

    write_result("OK", s_best, threshold, criterion)


if __name__ == "__main__":
    main()
