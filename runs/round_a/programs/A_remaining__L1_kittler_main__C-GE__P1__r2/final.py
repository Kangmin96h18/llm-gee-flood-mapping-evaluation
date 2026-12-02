import json
import math
import numpy as np


def write_result(status, split_index=None, threshold=None, criterion=None):
    out = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not isinstance(data, dict):
        write_result("INVALID_INPUT")
        return

    bin_edges = data.get("bin_edges")
    counts = data.get("counts")

    if not isinstance(bin_edges, list) or not isinstance(counts, list):
        write_result("INVALID_INPUT")
        return

    B = len(counts)
    if B < 1 or len(bin_edges) != B + 1:
        write_result("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in bin_edges):
        write_result("INVALID_INPUT")
        return

    if not all(is_valid_number(c) for c in counts):
        write_result("INVALID_INPUT")
        return

    edges = np.array(bin_edges, dtype=np.float64)
    cnts = np.array(counts, dtype=np.float64)

    if np.any(np.diff(edges) <= 0) or np.any(cnts < 0):
        write_result("INVALID_INPUT")
        return

    total_count = float(np.sum(cnts))
    if total_count <= 0.0 or B < 2:
        write_result("NO_VALID_SPLIT")
        return

    centers = 0.5 * (edges[:-1] + edges[1:])
    pos_mask = cnts > 0.0
    pos_cumsum = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_cumsum[-1])

    if total_pos < 4:
        write_result("NO_VALID_SPLIT")
        return

    w_cumsum = np.cumsum(cnts, dtype=np.float64)

    candidates = []
    for s in range(B - 1):
        pos0 = int(pos_cumsum[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = float(w_cumsum[s])
        w1 = float(total_count - w0)
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        P0 = w0 / total_count
        P1 = w1 / total_count

        c0 = cnts[: s + 1]
        x0 = centers[: s + 1]
        mu0 = float(np.sum(c0 * x0) / w0)
        var0 = float(np.sum(c0 * (x0 - mu0) ** 2) / w0)

        c1 = cnts[s + 1 :]
        x1 = centers[s + 1 :]
        mu1 = float(np.sum(c1 * x1) / w1)
        var1 = float(np.sum(c1 * (x1 - mu1) ** 2) / w1)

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
            candidates.append((s, J))

    if not candidates:
        write_result("NO_VALID_SPLIT")
        return

    J_min = min(J for _, J in candidates)
    chosen_s = None
    chosen_J = None
    for s, J in candidates:
        if J <= J_min + 1e-12:
            chosen_s = s
            chosen_J = J
            break

    threshold = float(edges[chosen_s + 1])
    write_result("OK", int(chosen_s), threshold, float(chosen_J))


if __name__ == "__main__":
    main()
