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


def write_output(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def parse_and_validate(data):
    if not isinstance(data, dict):
        return None, None
    if "bin_edges" not in data or "counts" not in data:
        return None, None

    raw_edges = data["bin_edges"]
    raw_counts = data["counts"]

    if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
        return None, None

    b_len = len(raw_counts)
    if b_len < 1 or len(raw_edges) != b_len + 1:
        return None, None

    if not all(is_valid_number(x) for x in raw_edges):
        return None, None
    if not all(is_valid_number(c) for c in raw_counts):
        return None, None

    edges = np.asarray(raw_edges, dtype=np.float64)
    counts = np.asarray(raw_counts, dtype=np.float64)

    if np.any(counts < 0.0):
        return None, None
    if np.any(np.diff(edges) <= 0.0):
        return None, None

    return edges, counts


def compute_kittler(edges, counts):
    b_len = len(counts)
    if b_len < 2:
        return make_result("NO_VALID_SPLIT")

    pos_mask = counts > 0.0
    if int(np.sum(pos_mask)) < 4:
        return make_result("NO_VALID_SPLIT")

    centres = 0.5 * (edges[:-1] + edges[1:])
    total_count = float(np.sum(counts))
    if not math.isfinite(total_count) or total_count <= 0.0:
        return make_result("NO_VALID_SPLIT")

    pos_prefix = np.cumsum(pos_mask, dtype=np.int64)
    total_pos = int(pos_prefix[-1])

    valid_splits = []
    criteria = []

    if b_len <= 4096:
        for s in range(b_len - 1):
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

            j_val = (
                1.0
                + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
                - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
            )
            if math.isfinite(j_val):
                valid_splits.append(s)
                criteria.append(j_val)
    else:
        w0_arr = np.zeros(b_len, dtype=np.float64)
        m2_0_arr = np.zeros(b_len, dtype=np.float64)
        w = 0.0
        mu = 0.0
        m2 = 0.0
        for i in range(b_len):
            c = float(counts[i])
            if c > 0.0:
                w_new = w + c
                delta = float(centres[i]) - mu
                mu += (c / w_new) * delta
                m2 += c * delta * (float(centres[i]) - mu)
                w = w_new
            w0_arr[i] = w
            m2_0_arr[i] = m2

        w1_arr = np.zeros(b_len, dtype=np.float64)
        m2_1_arr = np.zeros(b_len, dtype=np.float64)
        w = 0.0
        mu = 0.0
        m2 = 0.0
        for i in range(b_len - 1, -1, -1):
            c = float(counts[i])
            if c > 0.0:
                w_new = w + c
                delta = float(centres[i]) - mu
                mu += (c / w_new) * delta
                m2 += c * delta * (float(centres[i]) - mu)
                w = w_new
            w1_arr[i] = w
            m2_1_arr[i] = m2

        for s in range(b_len - 1):
            pos0 = int(pos_prefix[s])
            pos1 = total_pos - pos0
            if pos0 < 2 or pos1 < 2:
                continue

            w0 = float(w0_arr[s])
            w1 = float(w1_arr[s + 1])
            if w0 <= 0.0 or w1 <= 0.0:
                continue

            var0 = float(m2_0_arr[s]) / w0
            var1 = float(m2_1_arr[s + 1]) / w1
            if var0 <= 0.0 or var1 <= 0.0:
                continue

            p0 = w0 / total_count
            p1 = w1 / total_count
            sigma0 = math.sqrt(var0)
            sigma1 = math.sqrt(var1)

            j_val = (
                1.0
                + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
                - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
            )
            if math.isfinite(j_val):
                valid_splits.append(s)
                criteria.append(j_val)

    if not valid_splits:
        return make_result("NO_VALID_SPLIT")

    j_min = min(criteria)
    tol = 1e-12
    for s, j_val in zip(valid_splits, criteria):
        if j_val <= j_min + tol:
            return make_result(
                status="OK",
                split_index=int(s),
                threshold=float(edges[s + 1]),
                criterion=float(j_val),
            )

    return make_result("NO_VALID_SPLIT")


def main():
    try:
        raw_text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception:
        write_output(make_result("INVALID_INPUT"))
        return

    edges, counts = parse_and_validate(data)
    if edges is None or counts is None:
        write_output(make_result("INVALID_INPUT"))
        return

    result = compute_kittler(edges, counts)
    write_output(result)


if __name__ == "__main__":
    main()
