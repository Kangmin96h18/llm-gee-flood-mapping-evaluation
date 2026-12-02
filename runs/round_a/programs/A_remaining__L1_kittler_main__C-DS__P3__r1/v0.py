import json
import math
from pathlib import Path


def null_result(status):
    return {
        "status": status,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def solve(data):
    if not isinstance(data, dict):
        return null_result("INVALID_INPUT")

    if "bin_edges" not in data or "counts" not in data:
        return null_result("INVALID_INPUT")

    edges_raw = data["bin_edges"]
    counts_raw = data["counts"]

    if not isinstance(edges_raw, list) or not isinstance(counts_raw, list):
        return null_result("INVALID_INPUT")

    B = len(counts_raw)
    if B < 1 or len(edges_raw) != B + 1:
        return null_result("INVALID_INPUT")

    try:
        edges = [float(v) for v in edges_raw]
        counts = [float(v) for v in counts_raw]
    except (TypeError, ValueError, OverflowError):
        return null_result("INVALID_INPUT")

    for v in edges:
        if not math.isfinite(v):
            return null_result("INVALID_INPUT")
    for v in counts:
        if not math.isfinite(v):
            return null_result("INVALID_INPUT")
        if v < 0.0:
            return null_result("INVALID_INPUT")

    for i in range(B):
        if not (edges[i] < edges[i + 1]):
            return null_result("INVALID_INPUT")

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    try:
        total = math.fsum(counts)
    except (OverflowError, ValueError):
        total = math.inf

    if total == 0.0:
        return null_result("NO_VALID_SPLIT")

    if not math.isfinite(total):
        max_count = max(counts)
        if max_count == 0.0:
            return null_result("NO_VALID_SPLIT")
        counts = [v / max_count for v in counts]
        total = math.fsum(counts)

    # Suffix statistics for classes [i, B-1], using weighted Welford updates.
    suffix_n = [0.0] * (B + 1)
    suffix_mean = [0.0] * (B + 1)
    suffix_m2 = [0.0] * (B + 1)
    suffix_pos = [0] * (B + 1)

    n = 0.0
    mean = 0.0
    m2 = 0.0
    pos = 0

    for i in range(B - 1, -1, -1):
        w = counts[i]
        if w > 0.0:
            x = centers[i]
            new_n = n + w
            delta = x - mean
            new_mean = mean + (w / new_n) * delta
            new_m2 = m2 + w * delta * (x - new_mean)
            n, mean, m2 = new_n, new_mean, new_m2
            pos += 1

        suffix_n[i] = n
        suffix_mean[i] = mean
        suffix_m2[i] = m2
        suffix_pos[i] = pos

    def direct_variance(left, right, weight_sum, class_mean):
        terms = []
        for j in range(left, right + 1):
            w = counts[j]
            if w > 0.0:
                d = centers[j] - class_mean
                terms.append(w * d * d)
        return math.fsum(terms) / weight_sum

    candidates = []

    left_n = 0.0
    left_mean = 0.0
    left_m2 = 0.0
    left_pos = 0

    for s in range(B - 1):
        w = counts[s]
        if w > 0.0:
            x = centers[s]
            new_n = left_n + w
            delta = x - left_mean
            new_mean = left_mean + (w / new_n) * delta
            new_m2 = left_m2 + w * delta * (x - new_mean)
            left_n, left_mean, left_m2 = new_n, new_mean, new_m2
            left_pos += 1

        right_n = suffix_n[s + 1]
        right_mean = suffix_mean[s + 1]
        right_m2 = suffix_m2[s + 1]
        right_pos = suffix_pos[s + 1]

        if left_pos < 2 or right_pos < 2:
            continue
        if left_n <= 0.0 or right_n <= 0.0:
            continue

        var0 = left_m2 / left_n
        var1 = right_m2 / right_n

        # Fallback only for floating-point safety. Validity itself is decided
        # by the positive-bin counts above.
        if not math.isfinite(var0) or var0 <= 0.0:
            var0 = direct_variance(0, s, left_n, left_mean)
        if not math.isfinite(var1) or var1 <= 0.0:
            var1 = direct_variance(s + 1, B - 1, right_n, right_mean)

        if not (math.isfinite(var0) and math.isfinite(var1)):
            continue
        if var0 <= 0.0 or var1 <= 0.0:
            continue

        P0 = left_n / total
        P1 = right_n / total
        if P0 <= 0.0 or P1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        try:
            value = (
                1.0
                + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
                - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
            )
        except ValueError:
            continue

        if math.isfinite(value):
            candidates.append((s, value))

    if not candidates:
        return null_result("NO_VALID_SPLIT")

    min_value = min(value for _, value in candidates)
    selected_split = None
    selected_value = None

    for s, value in candidates:
        if value <= min_value + 1e-12:
            selected_split = s
            selected_value = value
            break

    return {
        "status": "OK",
        "split_index": int(selected_split),
        "threshold": float(edges[selected_split + 1]),
        "criterion": float(selected_value),
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        result = null_result("INVALID_INPUT")
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
