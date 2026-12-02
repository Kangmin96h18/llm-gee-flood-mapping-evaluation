import json
import math
from pathlib import Path


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def no_valid_result():
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def midpoint(a, b):
    m = (a + b) * 0.5
    if math.isfinite(m):
        return m
    return a * 0.5 + b * 0.5


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result(invalid_result())
        return

    if not isinstance(data, dict):
        write_result(invalid_result())
        return

    counts = data.get("counts")
    edges = data.get("bin_edges")

    if not isinstance(counts, list) or not isinstance(edges, list):
        write_result(invalid_result())
        return

    b = len(counts)
    if b < 1 or len(edges) != b + 1:
        write_result(invalid_result())
        return

    try:
        c = [float(v) for v in counts]
        e = [float(v) for v in edges]
    except (TypeError, ValueError):
        write_result(invalid_result())
        return

    for v in e:
        if not math.isfinite(v):
            write_result(invalid_result())
            return

    for i in range(b):
        if e[i] >= e[i + 1]:
            write_result(invalid_result())
            return

    for v in c:
        if not math.isfinite(v) or v < 0.0:
            write_result(invalid_result())
            return

    total = math.fsum(c)
    if total == 0.0:
        write_result(no_valid_result())
        return

    xs = [midpoint(e[i], e[i + 1]) for i in range(b)]

    # Prefix statistics for bins 0..i.
    prefix_weight = [0.0] * b
    prefix_var = [0.0] * b
    prefix_positive = [0] * b

    w = 0.0
    mean = 0.0
    m2 = 0.0
    positive = 0

    for i, ci in enumerate(c):
        if ci > 0.0:
            new_w = w + ci
            delta = xs[i] - mean
            mean += (ci / new_w) * delta
            m2 += ci * delta * (xs[i] - mean)
            w = new_w
            positive += 1

        prefix_weight[i] = w
        prefix_positive[i] = positive
        if w > 0.0:
            prefix_var[i] = m2 / w
        else:
            prefix_var[i] = 0.0

    def fallback_var(start, end, weight):
        mean_fb = math.fsum(
            c[j] * xs[j]
            for j in range(start, end + 1)
            if c[j] > 0.0
        ) / weight
        m2_fb = math.fsum(
            c[j] * (xs[j] - mean_fb) * (xs[j] - mean_fb)
            for j in range(start, end + 1)
            if c[j] > 0.0
        )
        return m2_fb / weight

    def evaluate_splits(find_min, known_min=None):
        suffix_weight = 0.0
        suffix_mean = 0.0
        suffix_m2 = 0.0
        suffix_positive = 0

        if find_min:
            best_min = math.inf
            best_split = None
            best_j = None
        else:
            best_min = None
            best_split = None
            best_j = None

        tol = 1e-12

        for s in range(b - 2, -1, -1):
            i = s + 1
            ci = c[i]

            if ci > 0.0:
                new_w = suffix_weight + ci
                delta = xs[i] - suffix_mean
                suffix_mean += (ci / new_w) * delta
                suffix_m2 += ci * delta * (xs[i] - suffix_mean)
                suffix_weight = new_w
                suffix_positive += 1

            w0 = prefix_weight[s]
            if (
                w0 <= 0.0
                or suffix_weight <= 0.0
                or prefix_positive[s] < 2
                or suffix_positive < 2
            ):
                continue

            v0 = prefix_var[s]
            if v0 <= 0.0:
                v0 = fallback_var(0, s, w0)

            v1 = suffix_m2 / suffix_weight
            if v1 <= 0.0:
                v1 = fallback_var(s + 1, b - 1, suffix_weight)

            if v0 <= 0.0 or v1 <= 0.0:
                continue

            p0 = w0 / total
            p1 = suffix_weight / total

            log_sigma_term = 0.0
            if p0 > 0.0:
                log_sigma_term += p0 * 0.5 * math.log(v0)
            if p1 > 0.0:
                log_sigma_term += p1 * 0.5 * math.log(v1)

            entropy_term = 0.0
            if p0 > 0.0:
                entropy_term += p0 * math.log(p0)
            if p1 > 0.0:
                entropy_term += p1 * math.log(p1)

            j = 1.0 + 2.0 * log_sigma_term - 2.0 * entropy_term

            if not math.isfinite(j):
                continue

            if find_min:
                if j < best_min:
                    best_min = j
            else:
                if j <= known_min + tol:
                    best_split = s
                    best_j = j

        if find_min:
            return best_min, best_split, best_j
        return best_min, best_split, best_j

    min_j, _, _ = evaluate_splits(True)

    if min_j == math.inf:
        write_result(no_valid_result())
        return

    _, best_split, best_j = evaluate_splits(False, min_j)

    if best_split is None or best_j is None:
        write_result(no_valid_result())
        return

    result = {
        "status": "OK",
        "split_index": int(best_split),
        "threshold": float(e[best_split + 1]),
        "criterion": float(best_j),
    }
    write_result(result)


if __name__ == "__main__":
    main()
