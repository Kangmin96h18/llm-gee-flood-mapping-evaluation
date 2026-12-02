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

    try:
        edges = np.asarray(raw_edges, dtype=np.float64)
        counts = np.asarray(raw_counts, dtype=np.float64)
    except (ValueError, TypeError):
        return None

    if edges.ndim != 1 or counts.ndim != 1:
        return None
    b = counts.size
    if b < 1 or edges.size != b + 1:
        return None
    if not np.all(np.isfinite(edges)) or not np.all(np.isfinite(counts)):
        return None
    if np.any(counts < 0.0):
        return None
    if np.any(np.diff(edges) <= 0.0):
        return None

    return edges, counts


def main():
    try:
        raw_text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception:
        write_result("INVALID_INPUT")
        return

    validated = validate_and_extract(data)
    if validated is None:
        write_result("INVALID_INPUT")
        return

    edges, counts = validated
    b = counts.size
    if b < 2:
        write_result("NO_VALID_SPLIT")
        return

    pos_mask = counts > 0.0
    if int(np.sum(pos_mask)) < 4:
        write_result("NO_VALID_SPLIT")
        return

    total_count = float(np.sum(counts))
    if total_count <= 0.0 or not math.isfinite(total_count):
        write_result("NO_VALID_SPLIT")
        return

    centres = 0.5 * (edges[:-1] + edges[1:])

    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])

    valid_splits = []
    j_values = []

    for s in range(b - 1):
        pos0 = int(pos_prefix[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = counts[: s + 1]
        x0 = centres[: s + 1]
        c1 = counts[s + 1 :]
        x1 = centres[s + 1 :]

        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total_count
        p1 = w1 / total_count
        if p0 <= 0.0 or p1 <= 0.0:
            continue

        mu0 = float(np.sum(c0 * x0)) / w0
        mu1 = float(np.sum(c1 * x1)) / w1

        var0 = float(np.sum(c0 * (x0 - mu0) ** 2)) / w0
        var1 = float(np.sum(c1 * (x1 - mu1) ** 2)) / w1

        if var0 <= 0.0 or var1 <= 0.0 or not math.isfinite(var0) or not math.isfinite(var1):
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(j):
            continue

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
    j_best = float(j_values[chosen_idx])
    threshold = float(edges[s_best + 1])

    write_result("OK", s_best, threshold, j_best)


if __name__ == "__main__":
    main()
