import json
import math
import sys


def write_result(result):
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f)


def write_no_valid_split():
    write_result({
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None
    })


def write_invalid_input():
    write_result({
        "status": "INVALID_INPUT",
        "split_index": None,
        "threshold": None,
        "criterion": None
    })


def main():
    # Read input
    try:
        with open('input.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        write_invalid_input()
        return

    # Extract fields
    try:
        bin_edges_raw = data['bin_edges']
        counts_raw = data['counts']
    except (KeyError, TypeError):
        write_invalid_input()
        return

    # Convert to float lists
    try:
        bin_edges = [float(x) for x in bin_edges_raw]
        counts = [float(x) for x in counts_raw]
    except (TypeError, ValueError):
        write_invalid_input()
        return

    B = len(counts)

    # Validate structural constraints
    if B < 1:
        write_invalid_input()
        return
    if len(bin_edges) != B + 1:
        write_invalid_input()
        return

    # Check bin_edges: finite and strictly increasing
    for e in bin_edges:
        if not math.isfinite(e):
            write_invalid_input()
            return
    for i in range(len(bin_edges) - 1):
        if bin_edges[i] >= bin_edges[i + 1]:
            write_invalid_input()
            return

    # Check counts: finite and non-negative
    for c in counts:
        if not math.isfinite(c):
            write_invalid_input()
            return
        if c < 0:
            write_invalid_input()
            return

    # Compute bin centres
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    total_count = sum(counts)

    # All-zero counts → no valid split
    if total_count <= 0.0:
        write_no_valid_split()
        return

    # Evaluate all candidate splits s = 0 .. B-2
    valid_splits = []  # list of (s, J)

    for s in range(B - 1):
        # Class 0: bins 0..s ; Class 1: bins s+1..B-1
        # Validity: each class must have >= 2 bins with positive count
        pos_0 = 0
        for i in range(s + 1):
            if counts[i] > 0:
                pos_0 += 1
        pos_1 = 0
        for i in range(s + 1, B):
            if counts[i] > 0:
                pos_1 += 1

        if pos_0 < 2 or pos_1 < 2:
            continue

        # Count sums for each class
        count_0 = 0.0
        for i in range(s + 1):
            count_0 += counts[i]
        count_1 = 0.0
        for i in range(s + 1, B):
            count_1 += counts[i]

        # Class shares
        P0 = count_0 / total_count
        P1 = count_1 / total_count

        # Count-weighted means
        mean_0 = 0.0
        for i in range(s + 1):
            mean_0 += counts[i] * centres[i]
        mean_0 /= count_0

        mean_1 = 0.0
        for i in range(s + 1, B):
            mean_1 += counts[i] * centres[i]
        mean_1 /= count_1

        # Population variances (no Bessel correction)
        var_0 = 0.0
        for i in range(s + 1):
            d = centres[i] - mean_0
            var_0 += counts[i] * d * d
        var_0 /= count_0

        var_1 = 0.0
        for i in range(s + 1, B):
            d = centres[i] - mean_1
            var_1 += counts[i] * d * d
        var_1 /= count_1

        sigma_0 = math.sqrt(var_0)
        sigma_1 = math.sqrt(var_1)

        # Kittler criterion
        J = (1.0
             + 2.0 * (P0 * math.log(sigma_0) + P1 * math.log(sigma_1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        valid_splits.append((s, J))

    if not valid_splits:
        write_no_valid_split()
        return

    # Find global minimum J
    J_min = min(J for _, J in valid_splits)

    # Choose smallest s with J(s) <= J_min + 1e-12
    chosen_s = None
    chosen_J = None
    for s, J in valid_splits:
        if J <= J_min + 1e-12:
            chosen_s = s
            chosen_J = J
            break

    threshold = bin_edges[chosen_s + 1]

    write_result({
        "status": "OK",
        "split_index": chosen_s,
        "threshold": threshold,
        "criterion": chosen_J
    })


if __name__ == '__main__':
    main()
