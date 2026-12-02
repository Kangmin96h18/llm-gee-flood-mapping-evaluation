import json
import math
import sys
import numpy as np


def write_result(status, split_index=None, threshold=None, criterion=None):
    out = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False, indent=2)


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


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

    if "bin_edges" not in data or "counts" not in data:
        write_result("INVALID_INPUT")
        return

    raw_edges = data["bin_edges"]
    raw_counts = data["counts"]

    if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
        write_result("INVALID_INPUT")
        return

    B = len(raw_counts)
    if B < 1 or len(raw_edges) != B + 1:
        write_result("INVALID_INPUT")
        return

    edges = []
    for e in raw_edges:
        if not is_valid_number(e):
            write_result("INVALID_INPUT")
            return
        edges.append(float(e))

    counts = []
    for c in raw_counts:
        if not is_valid_number(c):
            write_result("INVALID_INPUT")
            return
        cf = float(c)
        if cf < 0.0:
            write_result("INVALID_INPUT")
            return
        counts.append(cf)

    for i in range(B):
        if not (edges[i] < edges[i + 1]):
            write_result("INVALID_INPUT")
            return

    if B < 2:
        write_result("NO_VALID_SPLIT")
        return

    edges_arr = np.asarray(edges, dtype=np.float64)
    counts_arr = np.asarray(counts, dtype=np.float64)
    centres = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    pos_mask = counts_arr > 0.0
    total_pos_bins = int(np.sum(pos_mask))
    if total_pos_bins < 4:
        write_result("NO_VALID_SPLIT")
        return

    total_count = float(np.sum(counts_arr))
    if not (total_count > 0.0 and math.isfinite(total_count)):
        write_result("NO_VALID_SPLIT")
        return

    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    # Class 0 has bins 0..s -> pos_prefix[s] positive bins
    # Class 1 has bins s+1..B-1 -> total_pos_bins - pos_prefix[s] positive bins

    valid_s = np.where((pos_prefix[:-1] >= 2) & ((total_pos_bins - pos_prefix[:-1]) >= 2))[0]
    if valid_s.size == 0:
        write_result("NO_VALID_SPLIT")
        return

    candidates = []

    if B <= 8192:
        for s in valid_s:
            s_idx = int(s)
            c0 = counts_arr[: s_idx + 1]
            x0 = centres[: s_idx + 1]
            c1 = counts_arr[s_idx + 1 :]
            x1 = centres[s_idx + 1 :]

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

            J = (
                1.0
                + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
                - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
            )
            if math.isfinite(J):
                candidates.append((s_idx, J))
    else:
        # Welford forward and backward passes for large B
        w0_arr = np.zeros(B, dtype=np.float64)
        var0_arr = np.zeros(B, dtype=np.float64)
        w = 0.0
        mu = 0.0
        m2 = 0.0
        for i in range(B - 1):
            c = counts[i]
            if c > 0.0:
                w_new = w + c
                delta = float(centres[i]) - mu
                mu += (c / w_new) * delta
                m2 += c * delta * (float(centres[i]) - mu)
                w = w_new
            w0_arr[i] = w
            var0_arr[i] = (m2 / w) if w > 0.0 else 0.0

        w1_arr = np.zeros(B, dtype=np.float64)
        var1_arr = np.zeros(B, dtype=np.float64)
        w = 0.0
        mu = 0.0
        m2 = 0.0
        for i in range(B - 1, 0, -1):
            c = counts[i]
            if c > 0.0:
                w_new = w + c
                delta = float(centres[i]) - mu
                mu += (c / w_new) * delta
                m2 += c * delta * (float(centres[i]) - mu)
                w = w_new
            w1_arr[i - 1] = w
            var1_arr[i - 1] = (m2 / w) if w > 0.0 else 0.0

        for s in valid_s:
            s_idx = int(s)
            w0 = float(w0_arr[s_idx])
            w1 = float(w1_arr[s_idx])
            var0 = float(var0_arr[s_idx])
            var1 = float(var1_arr[s_idx])
            if w0 <= 0.0 or w1 <= 0.0 or var0 <= 0.0 or var1 <= 0.0:
                continue
            p0 = w0 / total_count
            p1 = w1 / total_count
            sigma0 = math.sqrt(var0)
            sigma1 = math.sqrt(var1)
            J = (
                1.0
                + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
                - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
            )
            if math.isfinite(J):
                candidates.append((s_idx, J))

    if not candidates:
        write_result("NO_VALID_SPLIT")
        return

    j_min = min(j for _, j in candidates)
    tol = 1e-12
    chosen_s = None
    chosen_j = None
    for s_idx, j in candidates:
        if j <= j_min + tol:
            chosen_s = s_idx
            chosen_j = j
            break

    threshold = float(edges[chosen_s + 1])
    if not (math.isfinite(threshold) and math.isfinite(chosen_j)):
        write_result("NO_VALID_SPLIT")
        return

    write_result("OK", int(chosen_s), threshold, float(chosen_j))


if __name__ == "__main__":
    main()
