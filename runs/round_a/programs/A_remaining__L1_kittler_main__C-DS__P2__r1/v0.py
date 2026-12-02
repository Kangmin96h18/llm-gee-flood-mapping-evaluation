import json
import math
from pathlib import Path


def parse_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def non_ok_result(status):
    return {
        "status": status,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result(non_ok_result("INVALID_INPUT"))
        return

    if not isinstance(data, dict):
        write_result(non_ok_result("INVALID_INPUT"))
        return

    raw_counts = data.get("counts")
    raw_edges = data.get("bin_edges")

    if not isinstance(raw_counts, list) or not isinstance(raw_edges, list):
        write_result(non_ok_result("INVALID_INPUT"))
        return

    try:
        counts = [parse_finite_number(v) for v in raw_counts]
        edges = [parse_finite_number(v) for v in raw_edges]
    except Exception:
        write_result(non_ok_result("INVALID_INPUT"))
        return

    b = len(counts)
    if b < 1 or len(edges) != b + 1:
        write_result(non_ok_result("INVALID_INPUT"))
        return

    if any(c < 0.0 for c in counts):
        write_result(non_ok_result("INVALID_INPUT"))
        return

    for i in range(b):
        if not (edges[i] < edges[i + 1]):
            write_result(non_ok_result("INVALID_INPUT"))
            return

    centers = [0.5 * edges[i] + 0.5 * edges[i + 1] for i in range(b)]
    if any(not math.isfinite(x) for x in centers):
        write_result(non_ok_result("INVALID_INPUT"))
        return

    # Prefix weighted Welford statistics for class 0.
    pref_w = [0.0] * (b + 1)
    pref_s = [0.0] * (b + 1)
    pref_pos = [0] * (b + 1)

    w = 0.0
    mean = 0.0
    s = 0.0
    positive_bins = 0

    for i in range(b):
        c = counts[i]
        if c > 0.0:
            new_w = w + c
            x = centers[i]
            delta = x - mean
            mean = mean + delta * c / new_w
            s = s + c * delta * (x - mean)
            w = new_w
            positive_bins += 1

        pref_w[i + 1] = w
        pref_s[i + 1] = s
        pref_pos[i + 1] = positive_bins

    total_count = pref_w[b]
    if not (total_count > 0.0):
        write_result(non_ok_result("NO_VALID_SPLIT"))
        return

    criterion_by_split = [None] * (b - 1)

    # Build class 1 from the right, and evaluate every split.
    w1 = 0.0
    mean1 = 0.0
    s1 = 0.0
    positive_bins1 = 0

    for split in range(b - 2, -1, -1):
        idx = split + 1
        c = counts[idx]

        if c > 0.0:
            new_w = w1 + c
            x = centers[idx]
            delta = x - mean1
            mean1 = mean1 + delta * c / new_w
            s1 = s1 + c * delta * (x - mean1)
            w1 = new_w
            positive_bins1 += 1

        boundary = split + 1

        w0 = pref_w[boundary]
        s0 = pref_s[boundary]
        pos0 = pref_pos[boundary]

        if w0 > 0.0 and w1 > 0.0 and pos0 >= 2 and positive_bins1 >= 2:
            var0 = s0 / w0
            var1 = s1 / w1

            if (
                var0 > 0.0
                and var1 > 0.0
                and math.isfinite(var0)
                and math.isfinite(var1)
            ):
                p0 = w0 / total_count
                p1 = w1 / total_count

                if p0 > 0.0 and p1 > 0.0:
                    criterion = 1.0
                    criterion += p0 * math.log(var0) + p1 * math.log(var1)
                    criterion -= 2.0 * (
                        p0 * math.log(p0) + p1 * math.log(p1)
                    )

                    if math.isfinite(criterion):
                        criterion_by_split[split] = criterion

    best = math.inf
    for value in criterion_by_split:
        if value is not None and value < best:
            best = value

    if math.isinf(best):
        write_result(non_ok_result("NO_VALID_SPLIT"))
        return

    selected_split = None
    selected_criterion = None

    for split, value in enumerate(criterion_by_split):
        if value is not None and value <= best + 1e-12:
            selected_split = split
            selected_criterion = value
            break

    if selected_split is None:
        write_result(non_ok_result("NO_VALID_SPLIT"))
        return

    result = {
        "status": "OK",
        "split_index": int(selected_split),
        "threshold": float(edges[selected_split + 1]),
        "criterion": float(selected_criterion),
    }
    write_result(result)


if __name__ == "__main__":
    main()
