import json
import math
from pathlib import Path


def is_valid_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def solve(data):
    if not isinstance(data, dict):
        return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    if 'bin_edges' not in data or 'counts' not in data:
        return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    bin_edges = data['bin_edges']
    counts = data['counts']

    if not isinstance(bin_edges, list) or not isinstance(counts, list):
        return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    B = len(counts)
    if B < 1 or len(bin_edges) != B + 1:
        return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    for edge in bin_edges:
        if not is_valid_number(edge):
            return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    for i in range(B):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    for c in counts:
        if not is_valid_number(c) or c < 0:
            return {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    edges = [float(x) for x in bin_edges]
    cnts = [float(c) for c in counts]

    total = math.fsum(cnts)
    if total <= 0.0 or B < 2:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}

    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]

    valid_candidates = []
    for s in range(B - 1):
        pos0 = sum(1 for i in range(0, s + 1) if cnts[i] > 0.0)
        pos1 = sum(1 for i in range(s + 1, B) if cnts[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = math.fsum(cnts[0:s + 1])
        w1 = math.fsum(cnts[s + 1:B])
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        P0 = w0 / total
        P1 = w1 / total

        mu0 = math.fsum(cnts[i] * centres[i] for i in range(0, s + 1)) / w0
        mu1 = math.fsum(cnts[i] * centres[i] for i in range(s + 1, B)) / w1

        var0 = math.fsum(cnts[i] * ((centres[i] - mu0) ** 2) for i in range(0, s + 1)) / w0
        var1 = math.fsum(cnts[i] * ((centres[i] - mu1) ** 2) for i in range(s + 1, B)) / w1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = 1.0 + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1)) - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
        if not math.isfinite(J):
            continue

        valid_candidates.append((s, J))

    if not valid_candidates:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}

    J_min = min(J for _, J in valid_candidates)
    selected_s = None
    selected_J = None
    for s, J in valid_candidates:
        if J <= J_min + 1e-12:
            selected_s = s
            selected_J = J
            break

    return {
        'status': 'OK',
        'split_index': int(selected_s),
        'threshold': float(edges[selected_s + 1]),
        'criterion': float(selected_J),
    }


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        result = solve(data)
    except Exception:
        result = {'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None}

    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
