import json
import math
from pathlib import Path


def write_result(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def main():
    invalid = {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}
    no_valid = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}

    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_result(invalid)
        return

    try:
        bin_edges = data['bin_edges']
        counts = data['counts']
    except (KeyError, TypeError):
        write_result(invalid)
        return

    if not isinstance(bin_edges, (list, tuple)) or not isinstance(counts, (list, tuple)):
        write_result(invalid)
        return

    B = len(counts)

    if B < 1 or len(bin_edges) != B + 1:
        write_result(invalid)
        return

    try:
        counts_f = [float(c) for c in counts]
        edges_f = [float(e) for e in bin_edges]
    except (TypeError, ValueError):
        write_result(invalid)
        return

    # Robustness: negative count check
    if any(c < 0 for c in counts_f):
        write_result(invalid)
        return

    total_count = sum(counts_f)

    if total_count <= 0:
        write_result(no_valid)
        return

    # Bin centres
    centres = [(edges_f[i] + edges_f[i + 1]) / 2.0 for i in range(B)]

    # Prefix sums
    prefix_count = [0.0] * (B + 1)
    prefix_wx = [0.0] * (B + 1)
    prefix_wx2 = [0.0] * (B + 1)
    prefix_pos = [0] * (B + 1)

    for i in range(B):
        prefix_count[i + 1] = prefix_count[i] + counts_f[i]
        prefix_wx[i + 1] = prefix_wx[i] + counts_f[i] * centres[i]
        prefix_wx2[i + 1] = prefix_wx2[i] + counts_f[i] * centres[i] * centres[i]
        prefix_pos[i + 1] = prefix_pos[i] + (1 if counts_f[i] > 0 else 0)

    # Evaluate all splits
    splits_J = []

    for s in range(B - 1):
        pos0 = prefix_pos[s + 1]
        pos1 = prefix_pos[B] - prefix_pos[s + 1]

        if pos0 < 2 or pos1 < 2:
            continue

        sum0 = prefix_count[s + 1]
        sum1 = prefix_count[B] - prefix_count[s + 1]

        P0 = sum0 / total_count
        P1 = sum1 / total_count

        mean0 = prefix_wx[s + 1] / sum0
        mean1 = (prefix_wx[B] - prefix_wx[s + 1]) / sum1

        var0 = prefix_wx2[s + 1] / sum0 - mean0 * mean0
        var1 = (prefix_wx2[B] - prefix_wx2[s + 1]) / sum1 - mean1 * mean1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        splits_J.append((s, J))

    if not splits_J:
        write_result(no_valid)
        return

    J_min = min(j for _, j in splits_J)

    best_s = None
    best_J = None
    for s, J in splits_J:
        if J <= J_min + 1e-12:
            best_s = s
            best_J = J
            break

    threshold = edges_f[best_s + 1]

    write_result({
        'status': 'OK',
        'split_index': best_s,
        'threshold': threshold,
        'criterion': best_J
    })


if __name__ == '__main__':
    main()
