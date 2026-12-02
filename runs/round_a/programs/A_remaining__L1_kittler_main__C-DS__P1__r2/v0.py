import json
import math
from decimal import Decimal, getcontext

TIE_TOL = 1e-12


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

    if "bin_edges" not in data or "counts" not in data:
        raise ValueError("missing required field")

    raw_edges = data["bin_edges"]
    raw_counts = data["counts"]

    if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
        raise ValueError("bin_edges and counts must be arrays")

    b = len(raw_counts)
    if b < 1 or len(raw_edges) != b + 1:
        raise ValueError("incompatible lengths")

    edges = []
    for value in raw_edges:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("edge is not numeric")
        x = float(value)
        if not math.isfinite(x):
            raise ValueError("edge is not finite")
        edges.append(x)

    counts = []
    for value in raw_counts:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("count is not numeric")
        c = float(value)
        if not math.isfinite(c):
            raise ValueError("count is not finite")
        if c < 0.0:
            raise ValueError("negative count")
        counts.append(c)

    for i in range(b):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("edges must be strictly increasing")

    return edges, counts


def direct_var(y, counts, start, end):
    n = math.fsum(counts[i] for i in range(start, end))
    if n <= 0.0:
        return 0.0
    s = math.fsum(counts[i] * y[i] for i in range(start, end))
    mean = s / n
    m2 = math.fsum(
        counts[i] * (y[i] - mean) * (y[i] - mean)
        for i in range(start, end)
    )
    return m2 / n


def decimal_log_sigma(y, counts, start, end):
    getcontext().prec = 60

    n = Decimal(0)
    s = Decimal(0)

    for i in range(start, end):
        c = counts[i]
        if c > 0.0:
            cd = Decimal.from_float(c)
            yd = Decimal.from_float(y[i])
            n += cd
            s += cd * yd

    if n <= 0:
        return None

    mean = s / n
    m2 = Decimal(0)

    for i in range(start, end):
        c = counts[i]
        if c > 0.0:
            cd = Decimal.from_float(c)
            diff = Decimal.from_float(y[i]) - mean
            m2 += cd * diff * diff

    var = m2 / n
    if var <= 0:
        return None

    return float(var.ln() / Decimal(2))


def get_log_sigma(n, m2, y, counts, start, end):
    if n > 0.0:
        var = m2 / n
        if var > 0.0 and math.isfinite(var):
            return 0.5 * math.log(var)

    var = direct_var(y, counts, start, end)
    if var > 0.0 and math.isfinite(var):
        return 0.5 * math.log(var)

    return decimal_log_sigma(y, counts, start, end)


def solve(edges, counts):
    b = len(counts)

    centres = []
    for i in range(b):
        a = edges[i]
        c = edges[i + 1]
        centre = (a + c) / 2.0
        if not math.isfinite(centre):
            centre = a / 2.0 + c / 2.0
        centres.append(centre)

    origin = centres[0]
    shifted = [x - origin for x in centres]

    if any(not math.isfinite(x) for x in shifted):
        shifted = centres[:]

    y = shifted

    # Suffix statistics: bins k .. b-1
    suf_n = [0.0] * (b + 1)
    suf_mean = [0.0] * (b + 1)
    suf_m2 = [0.0] * (b + 1)
    suf_pos = [0] * (b + 1)

    n = 0.0
    mean = 0.0
    m2 = 0.0
    pos = 0

    for i in range(b - 1, -1, -1):
        c = counts[i]

        if c > 0.0:
            xi = y[i]

            if n == 0.0:
                n = c
                mean = xi
                m2 = 0.0
            else:
                new_n = n + c
                delta = xi - mean
                mean += delta * (c / new_n)
                m2 += c * delta * (xi - mean)
                n = new_n

            pos += 1

        suf_n[i] = n
        suf_mean[i] = mean
        suf_m2[i] = m2
        suf_pos[i] = pos

    total = suf_n[0]
    if total <= 0.0 or not math.isfinite(total):
        return no_valid_result()

    # Prefix statistics: bins 0 .. s
    n0 = 0.0
    mean0 = 0.0
    m20 = 0.0
    pos0 = 0

    candidates = []

    for s in range(b - 1):
        c = counts[s]

        if c > 0.0:
            xi = y[s]

            if n0 == 0.0:
                n0 = c
                mean0 = xi
                m20 = 0.0
            else:
                new_n0 = n0 + c
                delta = xi - mean0
                mean0 += delta * (c / new_n0)
                m20 += c * delta * (xi - mean0)
                n0 = new_n0

            pos0 += 1

        k = s + 1
        n1 = suf_n[k]
        pos1 = suf_pos[k]

        if n0 <= 0.0 or n1 <= 0.0 or pos0 < 2 or pos1 < 2:
            continue

        partition_total = n0 + n1
        if partition_total <= 0.0 or not math.isfinite(partition_total):
            continue

        p0 = n0 / partition_total
        p1 = n1 / partition_total

        if p0 <= 0.0 or p1 <= 0.0 or p0 >= 1.0 or p1 >= 1.0:
            continue

        log_sigma0 = get_log_sigma(n0, m20, y, counts, 0, s + 1)
        log_sigma1 = get_log_sigma(n1, suf_m2[k], y, counts, k, b)

        if log_sigma0 is None or log_sigma1 is None:
            continue

        criterion = (
            1.0
            + 2.0 * (p0 * log_sigma0 + p1 * log_sigma1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )

        if math.isfinite(criterion):
            candidates.append((s, criterion))

    if not candidates:
        return no_valid_result()

    min_criterion = min(value for _, value in candidates)

    selected_split = None
    selected_criterion = None

    for s, value in candidates:
        if value <= min_criterion + TIE_TOL:
            selected_split = s
            selected_criterion = value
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
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        edges, counts = validate_input(data)
        result = solve(edges, counts)

    except Exception:
        result = invalid_result()

    try:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
    except Exception:
        pass


if __name__ == "__main__":
    main()
