import json
import math
from pathlib import Path
import numpy as np


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def out(status, s=None, thr=None, j=None):
    write({'status': status, 'split_index': s, 'threshold': thr, 'criterion': j})


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(data['bin_edges'], dtype=float)
        counts = np.array(data['counts'], dtype=float)
        if edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1 or len(counts) < 1:
            return out('INVALID_INPUT')
        if not np.all(np.isfinite(edges)) or not np.all(np.isfinite(counts)) or np.any(counts < 0):
            return out('INVALID_INPUT')
    except Exception:
        return out('INVALID_INPUT')

    B = len(counts)
    total = counts.sum()
    if total <= 0 or B < 2:
        return out('NO_VALID_SPLIT')
    x = (edges[:-1] + edges[1:]) / 2.0

    def stats(c, xs):
        n = c.sum()
        if np.count_nonzero(c > 0) < 2 or n <= 0:
            return None
        m = (c * xs).sum() / n
        v = (c * (xs - m) ** 2).sum() / n
        if not v > 0:
            v = 5e-324
        return n, v

    js = []
    for s in range(B - 1):
        a = stats(counts[:s + 1], x[:s + 1])
        b = stats(counts[s + 1:], x[s + 1:])
        if a is None or b is None:
            js.append(None)
            continue
        p0 = a[0] / total
        p1 = b[0] / total
        j = 1 + 2 * (p0 * 0.5 * math.log(a[1]) + p1 * 0.5 * math.log(b[1])) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        js.append(j if math.isfinite(j) else None)
    valid = [j for j in js if j is not None]
    if not valid:
        return out('NO_VALID_SPLIT')
    jm = min(valid)
    for s, j in enumerate(js):
        if j is not None and j <= jm + 1e-12:
            return out('OK', s, float(edges[s + 1]), float(j))
    out('NO_VALID_SPLIT')


if __name__ == '__main__':
    main()
