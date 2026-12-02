import json
import math
from pathlib import Path
import numpy as np


def write_result(status, split_index=None, threshold=None, criterion=None):
    out = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    Path("result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def main():
    try:
        raw = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not isinstance(raw, dict):
        write_result("INVALID_INPUT")
        return

    bin_edges_raw = raw.get("bin_edges")
    counts_raw = raw.get("counts")

    if not isinstance(bin_edges_raw, list) or not isinstance(counts_raw, list):
        write_result("INVALID_INPUT")
        return

    b_count = len(counts_raw)
    if b_count < 1 or len(bin_edges_raw) != b_count + 1:
        write_result("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in bin_edges_raw):
        write_result("INVALID_INPUT")
        return
    if not all(is_valid_number(c) for c in counts_raw):
        write_result("INVALID_INPUT")
        return

    edges = np.asarray(bin_edges_raw, dtype=np.float64)
    counts = np.asarray(counts_raw, dtype=np.float64)

    if np.any(np.diff(edges) <= 0.0) or np.any(counts < 0.0):
        write_result("INVALID_INPUT")
        return

    if b_count < 2:
        write_result("NO_VALID_SPLIT")
        return

    pos_mask = counts > 0.0
    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])
    if total_pos < 4:
        write_result("NO_VALID_SPLIT")
        return

    x = 0.5 * (edges[:-1] + edges[1:])
    w_prefix = np.cumsum(counts, dtype=np.float64)
    w_total = float(w_prefix[-1])
    if not (w_total > 0.0 and math.isfinite(w_total)):
        write_result("NO_VALID_SPLIT")
        return

    wx_prefix = np.cumsum(counts * x, dtype=np.float64)

    valid_s = []
    j_values = []

    for s in range(b_count - 1):
        pos0 = int(pos_prefix[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = float(w_prefix[s])
        w1 = float(w_total - w0)
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / w_total
        p1 = w1 / w_total
        if p0 <= 0.0 or p1 <= 0.0:
            continue

        mu0 = float(np.dot(counts[: s + 1], x[: s + 1]) / w0)
        mu1 = float(np.dot(counts[s + 1 :], x[s + 1 :]) / w1)

        var0 = float(np.dot(counts[: s + 1], (x[: s + 1] - mu0) ** 2) / w0)
        var1 = float(np.dot(counts[s + 1 :], (x[s + 1 :] - mu1) ** 2) / w1)

        if not (var0 > 0.0 and var1 > 0.0 and math.isfinite(var0) and math.isfinite(var1)):
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            valid_s.append(s)
            j_values.append(j_val)

    if not valid_s:
        write_result("NO_VALID_SPLIT")
        return

    j_min = min(j_values)
    chosen_idx = None
    for idx, j_val in enumerate(j_values):
        if j_val <= j_min + 1e-12:
            chosen_idx = idx
            break

    if chosen_idx is None:
        write_result("NO_VALID_SPLIT")
        return

    best_s = int(valid_s[chosen_idx])
    best_j = float(j_values[chosen_idx])
    threshold = float(edges[best_s + 1])

    if not (math.isfinite(best_j) and math.isfinite(threshold)):
        write_result("NO_VALID_SPLIT")
        return

    write_result("OK", split_index=best_s, threshold=threshold, criterion=best_j)


if __name__ == "__main__":
    main()
