import json
import math
from pathlib import Path
import numpy as np


def write_output(status, split_index=None, threshold=None, criterion=None):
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
    bin_edges = data["bin_edges"]
    counts = data["counts"]
    if not isinstance(bin_edges, list) or not isinstance(counts, list):
        return None
    b = len(counts)
    if b < 1 or len(bin_edges) != b + 1:
        return None

    edges_f = []
    for x in bin_edges:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        xf = float(x)
        if not math.isfinite(xf):
            return None
        edges_f.append(xf)

    for i in range(b):
        if not (edges_f[i] < edges_f[i + 1]):
            return None

    counts_f = []
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            return None
        cf = float(c)
        if not math.isfinite(cf) or cf < 0.0:
            return None
        counts_f.append(cf)

    return np.asarray(edges_f, dtype=np.float64), np.asarray(counts_f, dtype=np.float64)


def solve():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        write_output("INVALID_INPUT")
        return

    validated = validate_and_extract(data)
    if validated is None:
        write_output("INVALID_INPUT")
        return

    bin_edges, counts = validated
    b = len(counts)
    total_count = float(np.sum(counts))

    if b < 2 or total_count <= 0.0:
        write_output("NO_VALID_SPLIT")
        return

    centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    pos_mask = counts > 0.0
    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])

    if total_pos < 4:
        write_output("NO_VALID_SPLIT")
        return

    valid_splits = []
    j_values = []

    for s in range(b - 1):
        pos0 = int(pos_prefix[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = counts[: s + 1]
        x0 = centres[: s + 1]
        w0 = float(np.sum(c0))

        c1 = counts[s + 1 :]
        x1 = centres[s + 1 :]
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
        write_output("NO_VALID_SPLIT")
        return

    j_min = min(j_values)
    tol = 1e-12
    chosen_idx = None
    for idx, j in enumerate(j_values):
        if j <= j_min + tol:
            chosen_idx = idx
            break

    s_best = valid_splits[chosen_idx]
    j_best = j_values[chosen_idx]
    threshold = float(bin_edges[s_best + 1])

    write_output("OK", int(s_best), threshold, float(j_best))


if __name__ == "__main__":
    solve()
