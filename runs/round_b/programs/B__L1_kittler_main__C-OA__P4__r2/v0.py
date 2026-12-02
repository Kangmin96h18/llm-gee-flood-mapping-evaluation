import json
import numpy as np


def empty_result(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def solve(data):
    try:
        original_edges = data["bin_edges"]
        edges = np.asarray(original_edges, dtype=np.longdouble)
        weights = np.asarray(data["counts"], dtype=np.longdouble)
        if (edges.ndim != 1 or weights.ndim != 1 or len(weights) < 1
                or len(edges) != len(weights) + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(weights))
                or np.any(weights < 0)
                or not np.all(edges[1:] > edges[:-1])):
            return empty_result("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return empty_result("INVALID_INPUT")

    n = len(weights)
    if n < 4 or np.count_nonzero(weights) < 4:
        return empty_result("NO_VALID_SPLIT")

    # Extended precision accommodates the full range of finite double inputs,
    # including squared distances and products with very small counts.
    centers = (edges[:-1] + edges[1:]) / np.longdouble(2)
    total = np.sum(weights, dtype=np.longdouble)
    left_weight = np.zeros(n, dtype=np.longdouble)
    left_m2 = np.zeros(n, dtype=np.longdouble)
    left_support = np.zeros(n, dtype=np.int64)

    mass = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    support = 0
    anchor = np.longdouble(0)
    for i in range(n):
        w = weights[i]
        if w > 0:
            if support == 0:
                anchor = centers[i]
                mass = w
                mean = np.longdouble(0)
            else:
                x = centers[i] - anchor
                new_mass = mass + w
                delta = x - mean
                fraction = w / new_mass
                m2 += delta * delta * mass * fraction
                mean += delta * fraction
                mass = new_mass
            support += 1
        left_weight[i] = mass
        left_m2[i] = m2
        left_support[i] = support

    criteria = np.full(n - 1, np.longdouble(np.inf), dtype=np.longdouble)
    mass = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    support = 0
    anchor = np.longdouble(0)
    for i in range(n - 1, 0, -1):
        w = weights[i]
        if w > 0:
            if support == 0:
                anchor = centers[i]
                mass = w
                mean = np.longdouble(0)
            else:
                x = centers[i] - anchor
                new_mass = mass + w
                delta = x - mean
                fraction = w / new_mass
                m2 += delta * delta * mass * fraction
                mean += delta * fraction
                mass = new_mass
            support += 1
        s = i - 1
        # Validity depends on positive-bin support, not on rounded variance.
        if support >= 2 and left_support[s] >= 2:
            p0 = left_weight[s] / total
            p1 = mass / total
            log_v0 = np.log(left_m2[s]) - np.log(left_weight[s])
            log_v1 = np.log(m2) - np.log(mass)
            criteria[s] = (1 + p0 * log_v0 + p1 * log_v1
                           - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))

    minimum = np.min(criteria)
    if not np.isfinite(minimum):
        return empty_result("NO_VALID_SPLIT")
    chosen = int(np.flatnonzero(criteria <= minimum + np.longdouble("1e-12"))[0])
    return {"status": "OK", "split_index": chosen,
            "threshold": original_edges[chosen + 1],
            "criterion": float(criteria[chosen])}


def main():
    with open("input.json", "r", encoding="utf-8") as stream:
        data = json.load(stream)
    result = solve(data)
    with open("result.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
