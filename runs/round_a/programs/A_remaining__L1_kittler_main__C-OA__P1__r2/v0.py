import json
import math
import numpy as np


def outcome(status, split_index=None, threshold=None, criterion=None):
    return {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def solve(data):
    try:
        original_edges = data["bin_edges"]
        original_counts = data["counts"]
        if not isinstance(original_edges, list) or not isinstance(original_counts, list):
            return outcome("INVALID_INPUT")

        edges = np.asarray(original_edges, dtype=np.longdouble)
        counts = np.asarray(original_counts, dtype=np.longdouble)

        if (
            edges.ndim != 1
            or counts.ndim != 1
            or len(counts) < 1
            or len(edges) != len(counts) + 1
            or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or not np.all(edges[1:] > edges[:-1])
        ):
            return outcome("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome("INVALID_INPUT")

    b = len(counts)
    if np.count_nonzero(counts > 0) < 4:
        return outcome("NO_VALID_SPLIT")

    # Extended precision keeps both very small weights and squared distances
    # representable. Dividing before adding avoids overflowing the midpoint.
    x = edges[:-1] / 2 + edges[1:] / 2
    ld = np.longdouble

    def add_point(weight, mean, moment, point, count):
        if count == 0:
            return weight, mean, moment
        if weight == 0:
            return count, point, ld(0)

        combined = weight + count
        delta = point - mean
        # This form does not subtract nearly equal raw second moments.
        moment = moment + delta * delta * (weight / combined) * count

        # Anchor the mean at the heavier component.
        if weight >= count:
            mean = mean + delta * (count / combined)
        else:
            mean = point - delta * (weight / combined)
        return combined, mean, moment

    suffix_weight = np.zeros(b, dtype=np.longdouble)
    suffix_log_variance = np.full(b, np.nan, dtype=np.longdouble)

    weight = ld(0)
    mean = ld(0)
    moment = ld(0)
    positive_bins = 0

    for i in range(b - 1, -1, -1):
        count = counts[i]
        if count > 0:
            positive_bins += 1
        weight, mean, moment = add_point(
            weight, mean, moment, x[i], count
        )
        suffix_weight[i] = weight
        # Validity is determined by positive-bin count, not a variance test.
        if positive_bins >= 2:
            suffix_log_variance[i] = np.log(moment) - np.log(weight)

    total = suffix_weight[0]
    criteria = np.full(b - 1, np.inf, dtype=np.longdouble)
    weight = ld(0)
    mean = ld(0)
    moment = ld(0)
    positive_bins = 0

    for s in range(b - 1):
        count = counts[s]
        if count > 0:
            positive_bins += 1
        weight, mean, moment = add_point(
            weight, mean, moment, x[s], count
        )

        right_log_variance = suffix_log_variance[s + 1]
        if positive_bins < 2 or np.isnan(right_log_variance):
            continue

        p0 = weight / total
        p1 = suffix_weight[s + 1] / total
        left_log_variance = np.log(moment) - np.log(weight)

        # 2 * ln(sigma) = ln(variance).
        criteria[s] = (
            ld(1)
            + p0 * left_log_variance
            + p1 * right_log_variance
            - ld(2) * (p0 * np.log(p0) + p1 * np.log(p1))
        )

    minimum = np.min(criteria)
    if not np.isfinite(minimum):
        return outcome("NO_VALID_SPLIT")

    eligible = np.flatnonzero(criteria <= minimum + ld("1e-12"))
    split = int(eligible[0])
    criterion = float(criteria[split])
    if not math.isfinite(criterion):
        return outcome("NO_VALID_SPLIT")

    return outcome(
        "OK",
        split_index=split,
        threshold=original_edges[split + 1],
        criterion=criterion,
    )


def main():
    with open("input.json", "r", encoding="utf-8") as handle:
        data = json.load(handle)

    result = solve(data)

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
