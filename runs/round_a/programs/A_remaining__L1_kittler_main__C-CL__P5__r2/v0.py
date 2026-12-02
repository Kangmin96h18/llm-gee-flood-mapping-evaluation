import json
import math
from pathlib import Path
import numpy as np


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def null(status):
    write({'status': status, 'split_index': None, 'threshold': None, 'criterion': None})


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(data['bin_edges'], dtype=float)
        counts = np.array(data['counts'], dtype=float)
        if edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1 or len(counts) < 1:
            return null('INVALID_INPUT')
        if np.any(counts < 0) or not np.all(np.isfinite(counts)) or not np.all(np.isfinite(edges)):
            return null('INVALID_INPUT')
    except Exception:
        return null('INVALID_INPUT')

    B = len(counts)
    x = (edges[:-1] + edges[1:]) / 2.0
    total = counts.sum()
    if total <= 0 or B < 2:
        return null('NO_VALID_SPLIT')
    pos = (counts > 0).astype(int)
    cpos = np.cumsum(pos)
    npos = cpos[-1]

    Js = {}
    for s in range(B - 1):
        n0 = cpos[s]
        n1 = npos - n0
        if n0 < 2 or n1 < 2:
            continue
        w0 = counts[:s + 1]
        x0 = x[:s + 1]
        w1 = counts[s + 1:]
        x1 = x[s + 1:]
        W0 = w0.sum()
        W1 = w1.sum()
        if W0 <= 0 or W1 <= 0:
            continue
        m0 = (w0 * x0).sum() / W0
        m1 = (w1 * x1).sum() / W1
        v0 = (w0 * (x0 - m0) ** 2).sum() / W0
        v1 = (w1 * (x1 - m1) ** 2).sum() / W1
        if not (v0 > 0 and v1 > 0):
            continue
        P0 = W0 / (W0 + W1)
        P1 = W1 / (W0 + W1)
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        return null('NO_VALID_SPLIT')
    jmin = min(Js.values())
    for s in sorted(Js):
        if Js[s] <= jmin + 1e-12:
            write({'status': 'OK', 'split_index': int(s),
                   'threshold': float(edges[s + 1]), 'criterion': float(Js[s])})
            return


if __name__ == '__main__':
    main()
