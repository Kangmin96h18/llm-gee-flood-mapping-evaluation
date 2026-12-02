import json
import math
from pathlib import Path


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


def validate_input(data):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")

    counts_raw = data.get("counts")
    edges_raw = data.get("bin_edges")
    if not isinstance(counts_raw, list) or not isinstance(edges_raw, list):
        raise ValueError("counts and bin_edges must be arrays")

    b = len(counts_raw)
    if b < 1 or len(edges_raw) != b + 1:
        raise ValueError("incompatible array lengths")

    counts = []
    for value in counts_raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("count is not numeric")
        try:
            x = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("count is not finite")
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("count is not a finite non-negative number")
        counts.append(x)

    edges = []
    for value in edges_raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("edge is not numeric")
        try:
            x = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("edge is not finite")
        if not math.isfinite(x):
            raise ValueError("edge is not finite")
        edges.append(x)

    for i in range(b):
        if not edges[i] < edges[i + 1]:
            raise ValueError("bin edges must be strictly increasing")

    return counts, edges


def prefix_stats(values, counts):
    n = len(values)
    out_n = [0.0] * n
    out_m2 = [0.0] * n
    out_pos = [0] * n

    cur_n = 0.0
    cur_mean = 0.0
    cur_m2 = 0.0
    cur_pos = 0

    for i in range(n):
        c = counts[i]
        if c > 0.0:
            new_n = cur_n + c
            delta = values[i] - cur_mean
            new_mean = cur_mean + (c / new_n) * delta
            cur_m2 += c * delta * (values[i] - new_mean)
            cur_n = new_n
            cur_mean = new_mean
            cur_pos += 1

        out_n[i] = cur_n
        out_m2[i] = cur_m2
        out_pos[i] = cur_pos

    return out_n, out_m2, out_pos


def suffix_stats(values, counts):
    n = len(values)
    out_n = [0.0] * n
    out_m2 = [0.0] * n
    out_pos = [0] * n

    cur_n = 0.0
    cur_mean = 0.0
    cur_m2 = 0.0
    cur_pos = 0

    for i in range(n - 1, -1, -1):
        c = counts[i]
        if c > 0.0:
            new_n = cur_n + c
            delta = values[i] - cur_mean
            new_mean = cur_mean + (c / new_n) * delta
            cur_m2 += c * delta * (values[i] - new_mean)
            cur_n = new_n
            cur_mean = new_mean
            cur_pos += 1

        out_n[i] = cur_n
        out_m2[i] = cur_m2
        out_pos[i] = cur_pos

    return out_n, out_m2, out_pos


def compute_result(data):
    counts, edges = validate_input(data)
    b = len(counts)

    max_count = max(counts)
    if max_count == 0.0:
        return no_valid_result()

    # Scaling all counts by the same positive factor leaves P, means,
    # variances, and J unchanged, while preventing count overflow.
    scaled_counts = [c / max_count for c in counts]
    total = math.fsum(scaled_counts)
    if not math.isfinite(total) or total <= 0.0:
        return no_valid_result()

    centres = []
    for i in range(b):
        e0 = edges[i]
        e1 = edges[i + 1]
        d = e1 - e0
        if math.isfinite(d):
            centre = e0 + 0.5 * d
        else:
            centre = 0.5 * e0 + 0.5 * e1
        centres.append(centre)

    # Work with translated and scaled centres.  This keeps the Welford
    # calculations well-conditioned even for very large edge magnitudes.
    origin = 0.5 * centres[0] + 0.5 * centres[-1]
    shifted = [x - origin for x in centres]
    scale = max(abs(x) for x in shifted)
    if not math.isfinite(scale):
        return no_valid_result()

    if scale == 0.0:
        values = [0.0] * b
        log_scale = 0.0
    else:
        values = [x / scale for x in shifted]
        log_scale = math.log(scale)

    pre_n, pre_m2, pre_pos = prefix_stats(values, scaled_counts)
    suf_n, suf_m2, suf_pos = suffix_stats(values, scaled_counts)

    candidates = []

    for split in range(b - 1):
        # A class has positive population variance exactly when at least
        # two of its bins have positive count.  This is the required rule.
        if pre_pos[split] < 2 or suf_pos[split + 1] < 2:
            continue

        n0 = pre_n[split]
        n1 = suf_n[split + 1]
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        var0 = pre_m2[split] / n0
        var1 = suf_m2[split + 1] / n1

        # For valid classes these are strictly positive.  The guard only
        # avoids taking logarithms of invalid floating-point roundoff.
        if var0 <= 0.0 or var1 <= 0.0:
            continue

        p0 = n0 / total
        p1 = n1 / total
        if p0 <= 0.0 or p1 <= 0.0:
            continue

        log_sigma0 = log_scale + 0.5 * math.log(var0)
        log_sigma1 = log_scale + 0.5 * math.log(var1)

        entropy_term = p0 * math.log(p0) + p1 * math.log(p1)
        criterion = (
            1.0
            + 2.0 * (p0 * log_sigma0 + p1 * log_sigma1)
            - 2.0 * entropy_term
        )

        if math.isfinite(criterion):
            candidates.append((split, criterion))

    if not candidates:
        return no_valid_result()

    min_criterion = min(j for _, j in candidates)
    cutoff = min_criterion + 1e-12

    selected_split = None
    selected_criterion = None
    for split, criterion in candidates:
        if criterion <= cutoff:
            selected_split = split
            selected_criterion = criterion
            break

    if selected_split is None:
        return no_valid_result()

    return {
        "status": "OK",
        "split_index": int(selected_split),
        "threshold": float(edges[selected_split + 1]),
        "criterion": float(selected_criterion),
    }


def main():
    try:
        text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(text)
    except Exception:
        result = invalid_result()
    else:
        try:
            result = compute_result(data)
        except Exception:
            result = invalid_result()

    try:
        Path("result.json").write_text(
            json.dumps(result, allow_nan=False, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


if __name__ == "__main__":
    main()
