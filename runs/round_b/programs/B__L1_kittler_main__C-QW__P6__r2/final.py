
import json
import math
from pathlib import Path


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _result(status, split_index=None, threshold=None, criterion=None):
    return {
        'status': status,
        'split_index': split_index,
        'threshold': threshold,
        'criterion': criterion,
    }


def _validate(edges, counts):
    if not isinstance(edges, (list, tuple)) or not isinstance(counts, (list, tuple)):
        return False
    n = len(counts)
    if n < 1 or len(edges) != n + 1:
        return False
    for c in counts:
        if not _is_number(c):
            return False
        c = float(c)
        if not math.isfinite(c) or c < 0.0:
            return False
    prev = None
    for e in edges:
        if not _is_number(e):
            return False
        e = float(e)
        if not math.isfinite(e):
            return False
        if prev is not None and not (e > prev):
            return False
        prev = e
    return True


def kittler(edges, counts):
    b = len(counts)
    if b < 2:
        return _result('NO_VALID_SPLIT')

    centres = [(float(edges[i]) + float(edges[i + 1])) * 0.5 for i in range(b)]
    weights = [float(c) for c in counts]
    total = math.fsum(weights)
    if not math.isfinite(total) or total <= 0.0:
        return _result('NO_VALID_SPLIT')

    # Forward pass: cumulative state of class 0 = bins 0..s.
    w0_arr = [0.0] * b
    m2_arr = [0.0] * b
    pos_arr = [0] * b
    w0 = 0.0
    mean0 = 0.0
    m2_0 = 0.0
    pos0 = 0
    for s in range(b - 1):
        w = weights[s]
        x = centres[s]
        if w > 0.0:
            pos0 += 1
        w_new = w0 + w
        if w > 0.0:
            if w0 > 0.0:
                delta = x - mean0
                mean0 += delta * w / w_new
                m2_0 += w * delta * (x - mean0)
            else:
                mean0 = x
        w0 = w_new
        w0_arr[s] = w0
        m2_arr[s] = m2_0
        pos_arr[s] = pos0

    # Backward pass: class 1 = bins s+1..b-1, grown as s decreases.
    candidates = []
    w1 = 0.0
    mean1 = 0.0
    m2_1 = 0.0
    pos1 = 0
    for s in range(b - 2, -1, -1):
        w = weights[s + 1]
        x = centres[s + 1]
        if w > 0.0:
            pos1 += 1
        w_new = w1 + w
        if w > 0.0:
            if w1 > 0.0:
                delta = x - mean1
                mean1 += delta * w / w_new
                m2_1 += w * delta * (x - mean1)
            else:
                mean1 = x
        w1 = w_new

        # A class has non-positive variance exactly when fewer than two of
        # its bins have positive count; an empty class fails the same rule.
        if pos_arr[s] < 2 or pos1 < 2:
            continue
        wc0 = w0_arr[s]
        if wc0 <= 0.0 or w1 <= 0.0:
            continue
        var0 = m2_arr[s] / wc0
        var1 = m2_1 / w1
        if not (var0 > 0.0 and var1 > 0.0):
            continue
        if not (math.isfinite(var0) and math.isfinite(var1)):
            continue

        p0 = wc0 / total
        p1 = w1 / total
        if not (p0 > 0.0 and p1 > 0.0):
            continue

        j = (1.0
             + 2.0 * (p0 * 0.5 * math.log(var0) + p1 * 0.5 * math.log(var1))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(j):
            candidates.append((s, j))

    if not candidates:
        return _result('NO_VALID_SPLIT')

    candidates.sort(key=lambda item: item[0])
    j_min = min(item[1] for item in candidates)
    for s, j in candidates:
        if j <= j_min + 1e-12:
            return _result('OK', int(s), float(edges[s + 1]), float(j))
    return _result('NO_VALID_SPLIT')


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            result = _result('INVALID_INPUT')
        else:
            edges = data.get('bin_edges')
            counts = data.get('counts')
            if not _validate(edges, counts):
                result = _result('INVALID_INPUT')
            else:
                result = kittler(edges, counts)
    except Exception:
        result = _result('INVALID_INPUT')

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
