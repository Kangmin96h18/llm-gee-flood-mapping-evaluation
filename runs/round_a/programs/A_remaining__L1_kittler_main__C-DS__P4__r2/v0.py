import json
import math


def write_result(status, split_index=None, threshold=None, criterion=None):
    if status != "OK":
        split_index = None
        threshold = None
        criterion = None
    result = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, allow_nan=False)


def invalid_input():
    write_result("INVALID_INPUT")


def no_valid_split():
    write_result("NO_VALID_SPLIT")


def load_and_validate():
    with open("input.json", "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        return None
    raw_edges = data.get("bin_edges")
    raw_counts = data.get("counts")
    if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
        return None

    b = len(raw_counts)
    if b < 1 or len(raw_edges) != b + 1:
        return None

    edges = []
    for value in raw_edges:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            f = float(value)
        except (OverflowError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        edges.append(f)

    for i in range(b):
        if not (edges[i] < edges[i + 1]):
            return None

    counts = []
    for value in raw_counts:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            f = float(value)
        except (OverflowError, ValueError):
            return None
        if not math.isfinite(f) or f < 0.0:
            return None
        counts.append(f)

    return raw_edges, edges, counts, b


def main():
    try:
        parsed = load_and_validate()
    except Exception:
        invalid_input()
        return

    if parsed is None:
        invalid_input()
        return

    raw_edges, edges, counts, b = parsed

    if b < 2:
        no_valid_split()
        return

    centers = [0.0] * b
    for i in range(b):
        # Equivalent to (edges[i] + edges[i + 1]) / 2, avoiding overflow
        # when both edges are large and of the same sign.
        centers[i] = 0.5 * edges[i] + 0.5 * edges[i + 1]

    # Prefix statistics for bins 0..i, using weighted Welford updates.
    pref_w = [0.0] * b
    pref_mean = [0.0] * b
    pref_m2 = [0.0] * b
    pref_pos = [0] * b

    w = 0.0
    mean = 0.0
    m2 = 0.0
    pos = 0

    for i in range(b):
        c = counts[i]
        x = centers[i]
        if c > 0.0:
            if w == 0.0:
                w = c
                mean = x
                m2 = 0.0
                pos = 1
            else:
                new_w = w + c
                delta = x - mean
                new_mean = mean + (c / new_w) * delta
                m2 = m2 + c * delta * (x - new_mean)
                w = new_w
                mean = new_mean
                pos += 1

        pref_w[i] = w
        pref_mean[i] = mean
        pref_m2[i] = m2
        pref_pos[i] = pos

    total_count = pref_w[b - 1]
    if total_count <= 0.0:
        no_valid_split()
        return

    # Suffix statistics are accumulated while scanning splits from right to left.
    last = b - 1
    right_w = 0.0
    right_mean = 0.0
    right_m2 = 0.0
    right_pos = 0

    c = counts[last]
    if c > 0.0:
        right_w = c
        right_mean = centers[last]
        right_m2 = 0.0
        right_pos = 1

    criteria = [None] * (b - 1)

    for s in range(b - 2, -1, -1):
        left_w = pref_w[s]
        left_m2 = pref_m2[s]
        left_pos = pref_pos[s]

        # Validity is determined directly from positive-count bins:
        # each class must contain at least two such bins.
        if (
            left_w > 0.0
            and right_w > 0.0
            and left_pos >= 2
            and right_pos >= 2
        ):
            var0 = left_m2 / left_w
            var1 = right_m2 / right_w
            if var0 > 0.0 and var1 > 0.0:
                p0 = left_w / total_count
                p1 = right_w / total_count
                criterion = (
                    1.0
                    + p0 * math.log(var0)
                    + p1 * math.log(var1)
                    - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
                )
                if math.isfinite(criterion):
                    criteria[s] = criterion

        # Add bin s to the right class for the next (smaller) split index.
        c = counts[s]
        if c > 0.0:
            x = centers[s]
            if right_w == 0.0:
                right_w = c
                right_mean = x
                right_m2 = 0.0
                right_pos = 1
            else:
                new_w = right_w + c
                delta = x - right_mean
                new_mean = right_mean + (c / new_w) * delta
                right_m2 = right_m2 + c * delta * (x - new_mean)
                right_w = new_w
                right_mean = new_mean
                right_pos += 1

    minimum = None
    for value in criteria:
        if value is not None and (minimum is None or value < minimum):
            minimum = value

    if minimum is None:
        no_valid_split()
        return

    selected = None
    selected_criterion = None
    limit = minimum + 1e-12
    for s in range(b - 1):
        value = criteria[s]
        if value is not None and value <= limit:
            selected = s
            selected_criterion = value
            break

    if selected is None:
        no_valid_split()
        return

    write_result(
        "OK",
        split_index=selected,
        threshold=raw_edges[selected + 1],
        criterion=selected_criterion,
    )


if __name__ == "__main__":
    main()
