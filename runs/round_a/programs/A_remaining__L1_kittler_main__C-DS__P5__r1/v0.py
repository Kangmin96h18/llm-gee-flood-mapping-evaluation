import json
import math
from pathlib import Path


def _write_result(result):
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _null_result(status):
    return {
        "status": status,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _validate_input(raw_counts, raw_edges):
    if not isinstance(raw_counts, list) or not isinstance(raw_edges, list):
        raise ValueError("counts and bin_edges must be lists")

    b = len(raw_counts)
    if b < 1 or len(raw_edges) != b + 1:
        raise ValueError("incompatible lengths")

    counts = []
    for value in raw_counts:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("count is not a number")
        try:
            v = float(value)
        except Exception:
            raise ValueError("count is not finite")
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("count is negative or not finite")
        counts.append(v)

    edges = []
    previous = None
    for value in raw_edges:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("edge is not a number")
        try:
            v = float(value)
        except Exception:
            raise ValueError("edge is not finite")
        if not math.isfinite(v):
            raise ValueError("edge is not finite")
        if previous is not None and not (v > previous):
            raise ValueError("edges are not strictly increasing")
        edges.append(v)
        previous = v

    return counts, edges


def _compute(counts, edges):
    b = len(counts)

    max_count = max(counts)
    if max_count == 0.0:
        return _null_result("NO_VALID_SPLIT")

    # Scaling all counts by the same positive constant leaves shares,
    # means and variances unchanged in exact arithmetic.
    weights = [c / max_count for c in counts]
    total_weight = math.fsum(weights)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        return _null_result("NO_VALID_SPLIT")

    centres = [0.5 * edges[i] + 0.5 * edges[i + 1] for i in range(b)]

    # Work with an affine transformation x = shift + xscale * z.
    # This avoids unnecessary overflow/underflow while preserving variances.
    shift = centres[0]
    xmin = min(centres)
    xmax = max(centres)
    if xmax > xmin:
        xscale = xmax - xmin
        if math.isfinite(xscale) and xscale > 0.0:
            z = [(c - shift) / xscale for c in centres]
        else:
            xscale = max(abs(xmin), abs(xmax))
            if not math.isfinite(xscale) or xscale <= 0.0:
                xscale = 1.0
            z = [c / xscale - shift / xscale for c in centres]
    else:
        xscale = 1.0
        z = [c - shift for c in centres]

    if any(not math.isfinite(v) for v in z):
        return _null_result("NO_VALID_SPLIT")

    log_xscale = math.log(xscale)

    # Suffix moments for class 1: bins i .. b-1.
    q_count = [0.0] * (b + 1)
    q_mean = [0.0] * (b + 1)
    q_m2 = [0.0] * (b + 1)
    q_positive_bins = [0] * (b + 1)

    for i in range(b - 1, -1, -1):
        q_count[i] = q_count[i + 1]
        q_mean[i] = q_mean[i + 1]
        q_m2[i] = q_m2[i + 1]
        q_positive_bins[i] = q_positive_bins[i + 1]

        if counts[i] > 0.0:
            q_positive_bins[i] += 1

        w = weights[i]
        if w > 0.0:
            old_count = q_count[i + 1]
            new_count = old_count + w
            delta = z[i] - q_mean[i + 1]
            new_mean = q_mean[i + 1] + delta * (w / new_count)
            new_m2 = q_m2[i + 1] + w * delta * (z[i] - new_mean)
            q_count[i] = new_count
            q_mean[i] = new_mean
            q_m2[i] = new_m2

    criteria = [None] * (b - 1)

    # Prefix moments for class 0, built as the split moves to the right.
    p_count = 0.0
    p_mean = 0.0
    p_m2 = 0.0
    p_positive_bins = 0

    for s in range(b - 1):
        if counts[s] > 0.0:
            p_positive_bins += 1

        w = weights[s]
        if w > 0.0:
            new_count = p_count + w
            delta = z[s] - p_mean
            new_mean = p_mean + delta * (w / new_count)
            new_m2 = p_m2 + w * delta * (z[s] - new_mean)
            p_count = new_count
            p_mean = new_mean
            p_m2 = new_m2

        c0 = p_count
        c1 = q_count[s + 1]
        n0 = p_positive_bins
        n1 = q_positive_bins[s + 1]

        # Validity is determined directly by the number of positive-count bins.
        if n0 >= 2 and n1 >= 2 and c0 > 0.0 and c1 > 0.0:
            var0 = p_m2 / c0
            var1 = q_m2[s + 1] / c1

            if var0 > 0.0 and var1 > 0.0:
                p0 = c0 / total_weight
                p1 = c1 / total_weight

                if p0 > 0.0 and p1 > 0.0:
                    log_sigma0 = 0.5 * math.log(var0) + log_xscale
                    log_sigma1 = 0.5 * math.log(var1) + log_xscale

                    j = (
                        1.0
                        + 2.0 * (p0 * log_sigma0 + p1 * log_sigma1)
                        - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
                    )
                    if math.isfinite(j):
                        criteria[s] = j

    finite_criteria = [j for j in criteria if j is not None]
    if not finite_criteria:
        return _null_result("NO_VALID_SPLIT")

    minimum_j = min(finite_criteria)

    selected = None
    selected_criterion = None
    for s, j in enumerate(criteria):
        if j is not None and j <= minimum_j + 1e-12:
            selected = s
            selected_criterion = j
            break

    if selected is None:
        return _null_result("NO_VALID_SPLIT")

    threshold = edges[selected + 1]
    if not math.isfinite(threshold) or not math.isfinite(selected_criterion):
        return _null_result("NO_VALID_SPLIT")

    return {
        "status": "OK",
        "split_index": int(selected),
        "threshold": float(threshold),
        "criterion": float(selected_criterion),
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        raw_counts = data["counts"]
        raw_edges = data["bin_edges"]
    except Exception:
        _write_result(_null_result("INVALID_INPUT"))
        return

    try:
        counts, edges = _validate_input(raw_counts, raw_edges)
    except Exception:
        _write_result(_null_result("INVALID_INPUT"))
        return

    try:
        result = _compute(counts, edges)
    except Exception:
        result = _null_result("INVALID_INPUT")

    _write_result(result)


if __name__ == "__main__":
    main()
