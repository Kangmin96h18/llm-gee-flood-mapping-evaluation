import json
import math
from pathlib import Path
import numpy as np


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def solve(data):
    if not isinstance(data, dict):
        return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}
    if "bin_edges" not in data or "counts" not in data:
        return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}

    bin_edges_raw = data["bin_edges"]
    counts_raw = data["counts"]

    if not isinstance(bin_edges_raw, list) or not isinstance(counts_raw, list):
        return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}

    b = len(counts_raw)
    if b < 1 or len(bin_edges_raw) != b + 1:
        return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}

    if not all(is_valid_number(x) for x in bin_edges_raw) or not all(is_valid_number(c) for c in counts_raw):
        return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}

    bin_edges = [float(x) for x in bin_edges_raw]
    counts = [float(c) for c in counts_raw]

    for i in range(b):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}
        if counts[i] < 0.0:
            return {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}

    total_count = sum(counts)
    if b < 2 or total_count <= 0.0:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    centers = np.array([(bin_edges[i] + bin_edges[i + 1]) * 0.5 for i in range(b)], dtype=np.float64)
    counts_arr = np.array(counts, dtype=np.float64)
    pos_mask = counts_arr > 0.0

    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])
    if total_pos < 4:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    weight_prefix = np.cumsum(counts_arr)
    total_weight = float(weight_prefix[-1])

    candidates = []
    for s in range(b - 1):
        pos0 = int(pos_prefix[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = float(weight_prefix[s])
        w1 = total_weight - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        c0 = counts_arr[: s + 1]
        x0 = centers[: s + 1]
        mu0 = float(np.dot(c0, x0) / w0)
        var0 = float(np.dot(c0, (x0 - mu0) ** 2) / w0)

        c1 = counts_arr[s + 1 :]
        x1 = centers[s + 1 :]
        mu1 = float(np.dot(c1, x1) / w1)
        var1 = float(np.dot(c1, (x1 - mu1) ** 2) / w1)

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        p0 = w0 / total_weight
        p1 = w1 / total_weight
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
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    j_min = min(j for _, j in candidates)
    chosen_s, chosen_j = next((s, j) for s, j in candidates if j <= j_min + 1e-12)

    return {
        "status": "OK",
        "split_index": int(chosen_s),
        "threshold": float(bin_edges[chosen_s + 1]),
        "criterion": float(chosen_j),
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        result = {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}
    else:
        result = solve(data)

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
