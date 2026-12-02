import json
import math
from pathlib import Path


def solve():
    # Read input
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        result = {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Validate input structure
    try:
        bin_edges = data['bin_edges']
        counts = data['counts']

        if not isinstance(bin_edges, list) or not isinstance(counts, list):
            raise ValueError("Invalid types")

        B = len(counts)

        if len(bin_edges) != B + 1:
            raise ValueError("Incompatible lengths")

        if B < 1:
            raise ValueError("B must be >= 1")

        # Check counts: non-negative finite numbers
        for c in counts:
            if not isinstance(c, (int, float)):
                raise ValueError("Non-numeric count")
            if c < 0 or not math.isfinite(c):
                raise ValueError("Invalid count value")

        # Check bin_edges: strictly increasing finite numbers
        for e in bin_edges:
            if not isinstance(e, (int, float)):
                raise ValueError("Non-numeric edge")
            if not math.isfinite(e):
                raise ValueError("Non-finite edge")

        for i in range(len(bin_edges) - 1):
            if bin_edges[i] >= bin_edges[i + 1]:
                raise ValueError("bin_edges not strictly increasing")

    except (KeyError, ValueError, TypeError):
        result = {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Compute bin centres
    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    total_count = sum(counts)

    # All-zero counts → NO_VALID_SPLIT
    if total_count <= 0:
        result = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Need at least B >= 2 for any split to exist
    if B < 2:
        result = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Evaluate all candidate splits
    # Store (s, J) for valid splits
    valid_splits = []

    # Precompute prefix sums for efficiency
    prefix_count = [0.0] * (B + 1)
    prefix_cx = [0.0] * (B + 1)   # sum of count_i * center_i
    prefix_cx2 = [0.0] * (B + 1)  # sum of count_i * center_i^2
    prefix_pos = [0] * (B + 1)    # count of bins with positive count

    for i in range(B):
        prefix_count[i + 1] = prefix_count[i] + counts[i]
        prefix_cx[i + 1] = prefix_cx[i] + counts[i] * centers[i]
        prefix_cx2[i + 1] = prefix_cx2[i] + counts[i] * centers[i] * centers[i]
        prefix_pos[i + 1] = prefix_pos[i] + (1 if counts[i] > 0 else 0)

    for s in range(B - 1):
        # Class 0: bins 0..s, Class 1: bins s+1..B-1
        count0 = prefix_count[s + 1]
        count1 = prefix_count[B] - prefix_count[s + 1]

        # Empty class check
        if count0 <= 0 or count1 <= 0:
            continue

        # Variance validity: fewer than two bins with positive count → zero variance
        pos0 = prefix_pos[s + 1]
        pos1 = prefix_pos[B] - prefix_pos[s + 1]

        if pos0 < 2 or pos1 < 2:
            continue

        P0 = count0 / total_count
        P1 = count1 / total_count

        mean0 = prefix_cx[s + 1] / count0
        mean1 = (prefix_cx[B] - prefix_cx[s + 1]) / count1

        # Population variance: E[X^2] - (E[X])^2
        var0 = prefix_cx2[s + 1] / count0 - mean0 * mean0
        var1 = (prefix_cx2[B] - prefix_cx2[s + 1]) / count1 - mean1 * mean1

        # Guard against tiny negative due to floating point
        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        valid_splits.append((s, J))

    if not valid_splits:
        result = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Find J_min
    J_min = min(j for _, j in valid_splits)

    # Tie rule: choose smallest s with J(s) <= J_min + 1e-12
    chosen_s = None
    chosen_J = None
    for s, J in valid_splits:
        if J <= J_min + 1e-12:
            chosen_s = s
            chosen_J = J
            break

    result = {
        'status': 'OK',
        'split_index': chosen_s,
        'threshold': float(bin_edges[chosen_s + 1]),
        'criterion': chosen_J
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    solve()
