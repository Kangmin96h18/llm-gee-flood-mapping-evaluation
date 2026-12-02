import json
import math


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


def parse_finite_number(value):
    if isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return value


def compute_criterion(c0, q0, c1, q1, total, log_total):
    if c0 <= 0.0 or c1 <= 0.0 or q0 <= 0.0 or q1 <= 0.0:
        return None

    try:
        p0 = c0 / total
        p1 = c1 / total

        log_c0 = math.log(c0)
        log_c1 = math.log(c1)

        log_sigma0 = 0.5 * (math.log(q0) - log_c0)
        log_sigma1 = 0.5 * (math.log(q1) - log_c1)

        log_p0 = log_c0 - log_total
        log_p1 = log_c1 - log_total

        criterion = 1.0 + 2.0 * (
            p0 * (log_sigma0 - log_p0)
            + p1 * (log_sigma1 - log_p1)
        )
    except (ValueError, OverflowError, ZeroDivisionError):
        return None

    if not math.isfinite(criterion):
        return None
    return criterion


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    if "bin_edges" not in data or "counts" not in data:
        return invalid_result()

    edges_raw = data["bin_edges"]
    counts_raw = data["counts"]

    if not isinstance(edges_raw, list) or not isinstance(counts_raw, list):
        return invalid_result()

    B = len(counts_raw)
    if B < 1 or len(edges_raw) != B + 1:
        return invalid_result()

    edges = []
    for value in edges_raw:
        parsed = parse_finite_number(value)
        if parsed is None:
            return invalid_result()
        edges.append(parsed)

    for i in range(B):
        if not (edges[i] < edges[i + 1]):
            return invalid_result()

    counts = []
    for value in counts_raw:
        parsed = parse_finite_number(value)
        if parsed is None or parsed < 0.0:
            return invalid_result()
        counts.append(parsed)

    total = math.fsum(counts)
    if total <= 0.0:
        return no_valid_result()
    if not math.isfinite(total):
        return invalid_result()

    npref = [0.0] * (B + 1)
    mpref = [0.0] * (B + 1)
    qpref = [0.0] * (B + 1)
    ppref = [0] * (B + 1)

    for i in range(B):
        c = counts[i]
        x = 0.5 * edges[i] + 0.5 * edges[i + 1]

        n = npref[i]
        m = mpref[i]
        q = qpref[i]
        p = ppref[i]

        if c > 0.0:
            if n == 0.0:
                n2 = c
                m2 = x
                q2 = 0.0
            else:
                n2 = n + c
                delta = x - m
                m2 = m + delta * c / n2
                q2 = q + delta * delta * n * c / n2

            npref[i + 1] = n2
            mpref[i + 1] = m2
            qpref[i + 1] = q2
            ppref[i + 1] = p + 1
        else:
            npref[i + 1] = n
            mpref[i + 1] = m
            qpref[i + 1] = q
            ppref[i + 1] = p

    nsuf = [0.0] * (B + 1)
    msuf = [0.0] * (B + 1)
    qsuf = [0.0] * (B + 1)
    psuf = [0] * (B + 1)

    for i in range(B - 1, -1, -1):
        c = counts[i]
        x = 0.5 * edges[i] + 0.5 * edges[i + 1]

        n_next = nsuf[i + 1]
        m_next = msuf[i + 1]
        q_next = qsuf[i + 1]
        p_next = psuf[i + 1]

        if c > 0.0:
            if n_next == 0.0:
                nsuf[i] = c
                msuf[i] = x
                qsuf[i] = 0.0
            else:
                n_total = c + n_next
                delta = m_next - x
                nsuf[i] = n_total
                msuf[i] = x + delta * n_next / n_total
                qsuf[i] = q_next + delta * delta * c * n_next / n_total
            psuf[i] = p_next + 1
        else:
            nsuf[i] = n_next
            msuf[i] = m_next
            qsuf[i] = q_next
            psuf[i] = p_next

    log_total = math.log(total)
    best_min = None

    for s in range(B - 1):
        if ppref[s + 1] < 2 or psuf[s + 1] < 2:
            continue

        criterion = compute_criterion(
            npref[s + 1],
            qpref[s + 1],
            nsuf[s + 1],
            qsuf[s + 1],
            total,
            log_total,
        )

        if criterion is None:
            continue

        if best_min is None or criterion < best_min:
            best_min = criterion

    if best_min is None:
        return no_valid_result()

    chosen_s = None
    chosen_criterion = None

    for s in range(B - 1):
        if ppref[s + 1] < 2 or psuf[s + 1] < 2:
            continue

        criterion = compute_criterion(
            npref[s + 1],
            qpref[s + 1],
            nsuf[s + 1],
            qsuf[s + 1],
            total,
            log_total,
        )

        if criterion is None:
            continue

        if criterion <= best_min + 1e-12:
            chosen_s = s
            chosen_criterion = criterion
            break

    if chosen_s is None:
        return no_valid_result()

    return {
        "status": "OK",
        "split_index": chosen_s,
        "threshold": edges_raw[chosen_s + 1],
        "criterion": chosen_criterion,
    }


def write_result(result):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result(invalid_result())
        return

    try:
        result = solve(data)
    except Exception:
        result = invalid_result()

    write_result(result)


if __name__ == "__main__":
    main()
