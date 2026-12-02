import json
import math
from pathlib import Path
import numpy as np


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def out(status, s=None, t=None, j=None):
    write({'status': status, 'split_index': s, 'threshold': t, 'criterion': j})


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(data['bin_edges'], dtype=float)
        counts = np.array(data['counts'], dtype=float)
        if (edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1
                or len(counts) < 1 or np.any(counts < 0)
                or not np.all(np.isfinite(edges)) or not np.all(np.isfinite(counts))):
            out('INVALID_INPUT')
            return
    except Exception:
        out('INVALID_INPUT')
        return

    B = len(counts)
    x = (edges[:-1] + edges[1:]) / 2.0
    total = counts.sum()
    if B < 2 or total <= 0:
        out('NO_VALID_SPLIT')
        return

    best = []
    for s in range(B - 1):
        c0, x0 = counts[:s + 1], x[:s + 1]
        c1, x1 = counts[s + 1:], x[s + 1:]
        if np.count_nonzero(c0 > 0) < 2 or np.count_nonzero(c1 > 0) < 2:
            continue
        n0, n1 = c0.sum(), c1.sum()
        p0, p1 = n0 / total, n1 / total
        m0 = (c0 * x0).sum() / n0
        m1 = (c1 * x1).sum() / n1
        v0 = (c0 * (x0 - m0) ** 2).sum() / n0
        v1 = (c1 * (x1 - m1) ** 2).sum() / n1
        if not (v0 > 0):
            v0 = 5e-324
        if not (v1 > 0):
            v1 = 5e-324
        J = (1 + 2 * (p0 * 0.5 * math.log(v0) + p1 * 0.5 * math.log(v1))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(J):
            best.append((s, J))

    if not best:
        out('NO_VALID_SPLIT')
        return
    jmin = min(j for _, j in best)
    for s, J in best:
        if J <= jmin + 1e-12:
            out('OK', int(s), float(edges[s + 1]), float(J))
            return


if __name__ == '__main__':
    main()
