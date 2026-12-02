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
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val)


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

    bin_edges_raw = data["bin_edges"]
    counts_raw = data["counts"]

    if not isinstance(bin_edges_raw, list) or not isinstance(counts_raw, list):
        write_result("INVALID_INPUT")
        return

    B = len(counts_raw)
    if B < 1 or len(bin_edges_raw) != B + 1:
        write_result("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in bin_edges_raw) or not all(
        is_valid_number(c) for c in counts_raw
    ):
        write_result("INVALID_INPUT")
        return

    bin_edges = np.asarray(bin_edges_raw, dtype=np.float64)
    counts = np.asarray(counts_raw, dtype=np.float64)

    if np.any(counts < 0.0) or np.any(np.diff(bin_edges) <= 0.0):
        write_result("INVALID_INPUT")
        return

    total_count = float(np.sum(counts))
    if total_count <= 0.0 or B < 2:
        write_result("NO_VALID_SPLIT")
        return

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    pos_mask = counts > 0.0
    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])

    if total_pos < 4:
        write_result("NO_VALID_SPLIT")
        return

    candidates = []
    for s in range(B - 1):
        pos0 = int(pos_prefix[s])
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

        J = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(J):
            candidates.append((s, J))

    if not candidates:
        write_result("NO_VALID_SPLIT")
        return

    j_min = min(J for _, J in candidates)
    selected_s, selected_J = None, None
    for s, J in candidates:
        if J <= j_min + 1e-12:
            selected_s = s
            selected_J = J
            break

    if selected_s is None:
        write_result("NO_VALID_SPLIT")
        return

    threshold = float(bin_edges[selected_s + 1])
    write_result("OK", int(selected_s), threshold, float(selected_J))


if __name__ == "__main__":
    main()
