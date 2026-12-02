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
        edges = np.asarray(data['bin_edges'], dtype=float)
        counts = np.asarray(data['counts'], dtype=float)
        if edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1 or np.any(counts < 0):
            return out('INVALID_INPUT')
    except Exception:
        return out('INVALID_INPUT')
    B = len(counts)
    total = counts.sum()
    if B < 2 or total <= 0:
        return out('NO_VALID_SPLIT')
    x = (edges[:-1] + edges[1:]) / 2.0
    shift = float((x * counts).sum() / total)
    y = x - shift
    c0 = np.cumsum(counts)[:-1]
    m10 = np.cumsum(counts * y)[:-1]
    m20 = np.cumsum(counts * y * y)[:-1]
    c1 = total - c0
    # suffix sums computed directly for accuracy
    c1 = np.cumsum(counts[::-1])[::-1][1:]
    m11 = np.cumsum((counts * y)[::-1])[::-1][1:]
    m21 = np.cumsum((counts * y * y)[::-1])[::-1][1:]
    pos = (counts > 0).astype(int)
    n0 = np.cumsum(pos)[:-1]
    n1 = np.cumsum(pos[::-1])[::-1][1:]
    valid = (n0 >= 2) & (n1 >= 2) & (c0 > 0) & (c1 > 0)
    if not valid.any():
        return out('NO_VALID_SPLIT')
    with np.errstate(all='ignore'):
        P0 = c0 / (c0 + c1)
        P1 = c1 / (c0 + c1)
        mu0 = m10 / c0
        mu1 = m11 / c1
        v0 = np.maximum(m20 / c0 - mu0 ** 2, 1e-300)
        v1 = np.maximum(m21 / c1 - mu1 ** 2, 1e-300)
        J = 1 + 2 * (P0 * 0.5 * np.log(v0) + P1 * 0.5 * np.log(v1)) \
            - 2 * (P0 * np.log(P0) + P1 * np.log(P1))
    valid &= np.isfinite(J)
    if not valid.any():
        return out('NO_VALID_SPLIT')
    Jv = np.where(valid, J, np.inf)
    jmin = Jv.min()
    s = int(np.nonzero(Jv <= jmin + 1e-12)[0][0])
    out('OK', s, float(edges[s + 1]), float(J[s]))


if __name__ == '__main__':
    main()
