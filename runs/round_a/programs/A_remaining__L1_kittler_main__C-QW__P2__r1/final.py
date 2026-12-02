import json
import math
from pathlib import Path


def solve():
    # Read input
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        result = {'status': 'INVALID_INPUT', 'split_index': None,
                  'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                       encoding='utf-8')
        return

    # Validate structure
    try:
        bin_edges = data['bin_edges']
        counts = data['counts']

        if not isinstance(bin_edges, (list, tuple)):
            raise ValueError
        if not isinstance(counts, (list, tuple)):
            raise ValueError

        B = len(counts)
        if len(bin_edges) != B + 1:
            raise ValueError
        if B < 1:
            raise ValueError

        for c in counts:
            if not math.isfinite(c) or c < 0:
                raise ValueError

        for e in bin_edges:
            if not math.isfinite(e):
                raise ValueError

        for i in range(len(bin_edges) - 1):
            if bin_edges[i] >= bin_edges[i + 1]:
                raise ValueError

    except (KeyError, TypeError, ValueError):
        result = {'status': 'INVALID_INPUT', 'split_index': None,
                  'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                       encoding='utf-8')
        return

    total_count = sum(counts)

    # All-zero counts → NO_VALID_SPLIT
    if total_count == 0:
        result = {'status': 'NO_VALID_SPLIT', 'split_index': None,
                  'threshold': None, 'criterion': None}
        Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                       encoding='utf-8')
        return

    # Bin centres
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Prefix arrays for efficiency
    # prefix_count[i] = sum of counts[0..i-1]
    # prefix_cx[i]    = sum of counts[j]*centres[j] for j in 0..i-1
    # prefix_cx2[i]   = sum of counts[j]*centres[j]^2 for j in 0..i-1
    # prefix_pos[i]   = number of bins with positive count in 0..i-1
    prefix_count = [0.0] * (B + 1)
    prefix_cx = [0.0] * (B + 1)
    prefix_cx2 = [0.0] * (B + 1)
    prefix_pos = [0] * (B + 1)

    for i in range(B):
        prefix_count[i + 1] = prefix_count[i] + counts[i]
        prefix_cx[i + 1] = prefix_cx[i] + counts[i] * centres[i]
        prefix_cx2[i + 1] = prefix_cx2[i] + counts[i] * centres[i] * centres[i]
        prefix_pos[i + 1] = prefix_pos[i] + (1 if counts[i] > 0 else 0)

    valid_splits = []  # list of (s, J)

    for s in range(B - 1):
        # Class 0: bins 0..s, Class 1: bins s+1..B-1
        pos_0 = prefix_pos[s + 1]
        pos_1 = prefix_pos[B] - prefix_pos[s + 1]

        # Zero variance iff fewer than two bins have positive count
        if pos_0 < 2 or pos_1 < 2:
            continue

        sum_0 = prefix_count[s + 1]
        sum_1 = prefix_count[B] - prefix_count[s + 1]

        if sum_0 <= 0 or sum_1 <= 0:
            continue

        # Population variance: E[X^2] - (E[X])^2
        mean_0 = prefix_cx[s + 1] / sum_0
        mean_1 = (prefix_cx[B] - prefix_cx[s + 1]) / sum_1

        var_0 = prefix_cx2[s + 1] / sum_0 - mean_0 * mean_0
        var_1 = (prefix_cx2[B] - prefix_cx2[s + 1]) / sum_1 - mean_1 * mean_1

        # Safety: skip if numerical issues made variance non-positive
        if var_0 <= 0.0 or var_1 <= 0.0:
            continue

        P0 = sum_0 / total_count
        P1 = sum_1 / total_count

        sigma_0 = math.sqrt(var_0)
        sigma_1 = math.sqrt(var_1)

        # J = 1 + 2[P0*ln(σ0) + P1*ln(σ1)] - 2[P0*ln(P0) + P1*ln(P1)]
        J = (1.0
             + 2.0 * (P0 * math.log(sigma_0) + P1 * math.log(sigma_1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        if math.isfinite(J):
            valid_splits.append((s, J))

    if not valid_splits:
        result = {'status': 'NO_VALID_SPLIT', 'split_index': None,
                  'threshold': None, 'criterion': None}
    else:
        J_min = min(j for _, j in valid_splits)
        # Choose smallest s with J(s) <= J_min + 1e-12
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

    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')


if __name__ == '__main__':
    solve()
