import json
import math
from pathlib import Path
import numpy as np


def make_result(status, split_index=None, threshold=None, criterion=None):
    return {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def validate_and_extract(data):
    if not isinstance(data, dict):
        return None
    if "bin_edges" not in data or "counts" not in data:
        return None
    bin_edges = data["bin_edges"]
    counts = data["counts"]
    if not isinstance(bin_edges, (list, tuple)) or not isinstance(counts, (list, tuple)):
        return None
    b = len(counts)
    if b < 1 or len(bin_edges) != b + 1:
        return None

    edges_arr = []
    for x in bin_edges:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        xf = float(x)
        if not math.isfinite(xf):
            return None
        edges_arr.append(xf)

    for i in range(b):
        if not (edges_arr[i] < edges_arr[i + 1]):
            return None

    counts_arr = []
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            return None
        cf = float(c)
        if not math.isfinite(cf) or cf < 0.0:
            return None
        counts_arr.append(cf)

    return np.asarray(edges_arr, dtype=np.float64), np.asarray(counts_arr, dtype=np.float64)


def kittler_threshold(edges, counts):
    b = len(counts)
    if b < 2:
        return make_result("NO_VALID_SPLIT")

    total_count = float(np.sum(counts))
    if total_count <= 0.0 or not math.isfinite(total_count):
        return make_result("NO_VALID_SPLIT")

    pos_mask = counts > 0.0
    if int(np.sum(pos_mask)) < 4:
        return make_result("NO_VALID_SPLIT")

    centres = 0.5 * (edges[:-1] + edges[1:])
    pos_prefix = np.cumsum(pos_mask.astype(np.int64))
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
        return make_result("NO_VALID_SPLIT")

    j_min = min(j_values)
    for s, j in zip(valid_splits, j_values):
        if j <= j_min + 1e-12:
            return make_result(
                "OK",
                split_index=int(s),
                threshold=float(edges[s + 1]),
                criterion=float(j),
            )

    return make_result("NO_VALID_SPLIT")


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        result = make_result("INVALID_INPUT")
        Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return

    validated = validate_and_extract(data)
    if validated is None:
        result = make_result("INVALID_INPUT")
    else:
        edges, counts = validated
        result = kittler_threshold(edges, counts)

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
