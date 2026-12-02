import json
import math
from pathlib import Path
import numpy as np


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def out(status, s=None, t=None, j=None):
    return {'status': status, 'split_index': s, 'threshold': t, 'criterion': j}


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(data['bin_edges'], dtype=float)
        counts = np.array(data['counts'], dtype=float)
        if edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1:
            raise ValueError
        if not np.all(np.isfinite(counts)) or np.any(counts < 0) or not np.all(np.isfinite(edges)):
            raise ValueError
    except Exception:
        write(out('INVALID_INPUT'))
        return
    B = len(counts)
    total = counts.sum()
    if B < 2 or total <= 0:
        write(out('NO_VALID_SPLIT'))
        return
    x = (edges[:-1] + edges[1:]) / 2
    pos = (counts > 0).astype(int)
    cpos = np.cumsum(pos)
    npos = cpos[-1]
    Js = []
    for s in range(B - 1):
        n0 = cpos[s]
        n1 = npos - n0
        if n0 < 2 or n1 < 2:
            Js.append(None)
            continue
        c0 = counts[:s + 1]; x0 = x[:s + 1]
        c1 = counts[s + 1:]; x1 = x[s + 1:]
        w0 = c0.sum(); w1 = c1.sum()
        if w0 <= 0 or w1 <= 0:
            Js.append(None)
            continue
        m0 = (c0 * x0).sum() / w0
        m1 = (c1 * x1).sum() / w1
        v0 = (c0 * (x0 - m0) ** 2).sum() / w0
        v1 = (c1 * (x1 - m1) ** 2).sum() / w1
        if not (v0 > 0 and v1 > 0):
            Js.append(None)
            continue
        p0 = w0 / total; p1 = w1 / total
        J = (1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(J):
            Js.append(None)
            continue
        Js.append(J)
    valid = [j for j in Js if j is not None]
    if not valid:
        write(out('NO_VALID_SPLIT'))
        return
    jm = min(valid)
    for s, j in enumerate(Js):
        if j is not None and j <= jm + 1e-12:
            write(out('OK', s, float(edges[s + 1]), float(j)))
            return


if __name__ == '__main__':
    main()
