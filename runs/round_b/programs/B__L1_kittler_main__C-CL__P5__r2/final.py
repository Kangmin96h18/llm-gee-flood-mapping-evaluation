import json
import math
import numpy as np


def write(res):
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, allow_nan=False)


def main():
    try:
        d = json.load(open('input.json', encoding='utf-8'))
        edges = np.array(d['bin_edges'], dtype=float)
        c = np.array(d['counts'], dtype=float)
        if edges.ndim != 1 or c.ndim != 1 or len(edges) != len(c) + 1 or len(c) < 1 or np.any(c < 0):
            raise ValueError
    except Exception:
        write({'status': 'INVALID_INPUT', 'split_index': None, 'threshold': None, 'criterion': None})
        return
    B = len(c)
    x = (edges[:-1] + edges[1:]) / 2
    total = c.sum()
    nores = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    if total <= 0 or B < 2:
        write(nores)
        return
    pos = (c > 0).astype(int)
    cp = np.cumsum(pos)
    npos = cp[-1]
    Js = {}
    for s in range(B - 1):
        n0 = cp[s]
        n1 = npos - n0
        if n0 < 2 or n1 < 2:
            continue
        w0, x0 = c[:s + 1], x[:s + 1]
        w1, x1 = c[s + 1:], x[s + 1:]
        t0 = w0.sum()
        t1 = w1.sum()
        if t0 <= 0 or t1 <= 0:
            continue
        m0 = (w0 * x0).sum() / t0
        m1 = (w1 * x1).sum() / t1
        v0 = (w0 * (x0 - m0) ** 2).sum() / t0
        v1 = (w1 * (x1 - m1) ** 2).sum() / t1
        if not (v0 > 0 and v1 > 0):
            continue
        P0 = t0 / total
        P1 = t1 / total
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        write(nores)
        return
    jm = min(Js.values())
    for s in sorted(Js):
        if Js[s] <= jm + 1e-12:
            write({'status': 'OK', 'split_index': int(s),
                   'threshold': float(edges[s + 1]), 'criterion': float(Js[s])})
            return


main()
