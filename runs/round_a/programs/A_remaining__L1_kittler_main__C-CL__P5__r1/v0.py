import json
import math
from pathlib import Path
import numpy as np


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def out(status, s=None, thr=None, J=None):
    write({'status': status, 'split_index': s, 'threshold': thr, 'criterion': J})


def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(d['bin_edges'], dtype=float)
        w = np.array(d['counts'], dtype=float)
        if edges.ndim != 1 or w.ndim != 1 or len(edges) != len(w) + 1 or len(w) < 1:
            return out('INVALID_INPUT')
        if not np.all(np.isfinite(w)) or np.any(w < 0) or not np.all(np.isfinite(edges)):
            return out('INVALID_INPUT')
    except Exception:
        return out('INVALID_INPUT')

    B = len(w)
    total = float(w.sum())
    if total <= 0 or B < 2:
        return out('NO_VALID_SPLIT')
    x = (edges[:-1] + edges[1:]) / 2
    pos = (w > 0).astype(int)
    cpos = np.cumsum(pos)
    npos = int(cpos[-1])

    def stats_exact(lo, hi):
        ww = w[lo:hi]
        xx = x[lo:hi]
        sw = ww.sum()
        m = (ww * xx).sum() / sw
        v = (ww * (xx - m) ** 2).sum() / sw
        return sw, v

    if B > 4000:
        xs = x - (w * x).sum() / total
        cw = np.cumsum(w)
        cx = np.cumsum(w * xs)
        cxx = np.cumsum(w * xs * xs)

    Js = {}
    for s in range(B - 1):
        p0n = int(cpos[s])
        p1n = npos - p0n
        if p0n < 2 or p1n < 2:
            continue
        if B <= 4000:
            w0, v0 = stats_exact(0, s + 1)
            w1, v1 = stats_exact(s + 1, B)
        else:
            w0 = cw[s]; w1 = cw[-1] - w0
            m0 = cx[s] / w0
            v0 = cxx[s] / w0 - m0 * m0
            m1 = (cx[-1] - cx[s]) / w1
            v1 = (cxx[-1] - cxx[s]) / w1 - m1 * m1
        if not (v0 > 0 and v1 > 0 and w0 > 0 and w1 > 0):
            continue
        P0 = w0 / total
        P1 = w1 / total
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        return out('NO_VALID_SPLIT')
    jmin = min(Js.values())
    for s in sorted(Js):
        if Js[s] <= jmin + 1e-12:
            return out('OK', s, float(edges[s + 1]), float(Js[s]))
    return out('NO_VALID_SPLIT')


if __name__ == '__main__':
    main()
