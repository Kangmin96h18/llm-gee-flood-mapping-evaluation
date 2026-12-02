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


def validate_and_extract(data):
    if not isinstance(data, dict):
        return None
    if "bin_edges" not in data or "counts" not in data:
        return None
    raw_edges = data["bin_edges"]
    raw_counts = data["counts"]
    if not isinstance(raw_edges, (list, tuple)) or not isinstance(raw_counts, (list, tuple)):
        return None
    if len(raw_counts) < 1 or len(raw_edges) != len(raw_counts) + 1:
        return None

    try:
        for v in raw_edges:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
        for v in raw_counts:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
        edges = np.asarray(raw_edges, dtype=np.float64)
        counts = np.asarray(raw_counts, dtype=np.float64)
    except (ValueError, TypeError):
        return None

    if edges.ndim != 1 or counts.ndim != 1:
        return None
    if not (np.all(np.isfinite(edges)) and np.all(np.isfinite(counts))):
        return None
    if not np.all(np.diff(edges) > 0):
        return None
    if not np.all(counts >= 0):
        return None

    return edges, counts


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result("INVALID_INPUT")
        return

    validated = validate_and_extract(data)
    if validated is None:
        write_result("INVALID_INPUT")
        return

    edges, counts = validated
    b = len(counts)
    if b < 4:
        # Need at least 2 positive-count bins in each class, so at least 4 bins total
        write_result("NO_VALID_SPLIT")
        return

    pos_indices = np.flatnonzero(counts > 0.0)
    if len(pos_indices) < 4:
        write_result("NO_VALID_SPLIT")
        return

    # Class 0 (0..s) has >= 2 positive bins iff s >= pos_indices[1]
    # Class 1 (s+1..b-1) has >= 2 positive bins iff s + 1 <= pos_indices[-2], i.e. s <= pos_indices[-2] - 1
    s_start = int(pos_indices[1])
    s_end = int(pos_indices[-2]) - 1
    if s_start > s_end:
        write_result("NO_VALID_SPLIT")
        return

    centers = 0.5 * (edges[:-1] + edges[1:])
    total_count = float(np.sum(counts))
    if not (total_count > 0.0 and math.isfinite(total_count)):
        write_result("NO_VALID_SPLIT")
        return

    candidates = []
    for s in range(s_start, s_end + 1):
        c0 = counts[: s + 1]
        x0 = centers[: s + 1]
        c1 = counts[s + 1 :]
        x1 = centers[s + 1 :]

        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total_count
        p1 = w1 / total_count
        if p0 <= 0.0 or p1 <= 0.0:
            continue

        mu0 = float(np.dot(c0, x0)) / w0
        mu1 = float(np.dot(c1, x1)) / w1

        d0 = x0 - mu0
        d1 = x1 - mu1
        var0 = float(np.dot(c0, d0 * d0)) / w0
        var1 = float(np.dot(c1, d1 * d1)) / w1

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
            candidates.append((s, j_val))

    if not candidates:
        write_result("NO_VALID_SPLIT")
        return

    j_min = min(j_val for _, j_val in candidates)
    chosen_s = None
    chosen_j = None
    for s, j_val in candidates:
        if j_val <= j_min + 1e-12:
            chosen_s = s
            chosen_j = j_val
            break

    if chosen_s is None:
        write_result("NO_VALID_SPLIT")
        return

    threshold = float(edges[chosen_s + 1])
    write_result("OK", int(chosen_s), threshold, float(chosen_j))


if __name__ == "__main__":
    main()
