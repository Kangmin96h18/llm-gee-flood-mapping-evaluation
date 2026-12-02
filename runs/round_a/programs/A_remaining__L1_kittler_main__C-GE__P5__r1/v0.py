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


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def main():
    try:
        raw = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_output("INVALID_INPUT")
        return

    if not isinstance(raw, dict):
        write_output("INVALID_INPUT")
        return

    if "bin_edges" not in raw or "counts" not in raw:
        write_output("INVALID_INPUT")
        return

    bin_edges_raw = raw["bin_edges"]
    counts_raw = raw["counts"]

    if not isinstance(bin_edges_raw, list) or not isinstance(counts_raw, list):
        write_output("INVALID_INPUT")
        return

    b_len = len(counts_raw)
    if b_len < 1 or len(bin_edges_raw) != b_len + 1:
        write_output("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in bin_edges_raw) or not all(
        is_valid_number(c) for c in counts_raw
    ):
        write_output("INVALID_INPUT")
        return

    bin_edges = [float(x) for x in bin_edges_raw]
    counts = [float(c) for c in counts_raw]

    for i in range(b_len):
        if bin_edges[i] >= bin_edges[i + 1]:
            write_output("INVALID_INPUT")
            return
        if counts[i] < 0.0:
            write_output("INVALID_INPUT")
            return

    if b_len < 2:
        write_output("NO_VALID_SPLIT")
        return

    total_count = float(np.sum(counts))
    if total_count <= 0.0 or not math.isfinite(total_count):
        write_output("NO_VALID_SPLIT")
        return

    edges_arr = np.asarray(bin_edges, dtype=np.float64)
    counts_arr = np.asarray(counts, dtype=np.float64)
    centres = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    pos_mask = counts_arr > 0.0
    if int(np.sum(pos_mask)) < 4:
        write_output("NO_VALID_SPLIT")
        return

    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])

    candidates = []
    for s in range(b_len - 1):
        pos0 = int(pos_prefix[s])
        pos1 = total_pos - pos0
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = counts_arr[: s + 1]
        x0 = centres[: s + 1]
        c1 = counts_arr[s + 1 :]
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

        if var0 <= 0.0 or var1 <= 0.0:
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
        write_output("NO_VALID_SPLIT")
        return

    j_min = min(j for _, j in candidates)
    chosen_s = None
    chosen_j = None
    for s, j_val in candidates:
        if j_val <= j_min + 1e-12:
            chosen_s = s
            chosen_j = j_val
            break

    if chosen_s is None:
        write_output("NO_VALID_SPLIT")
        return

    threshold = float(bin_edges[chosen_s + 1])
    write_output("OK", int(chosen_s), threshold, float(chosen_j))


if __name__ == "__main__":
    main()
