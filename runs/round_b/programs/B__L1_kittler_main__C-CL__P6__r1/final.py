import json
import math
from pathlib import Path
import numpy as np


def out(status, s=None, thr=None, j=None):
    Path('result.json').write_text(json.dumps(
        {'status': status, 'split_index': s, 'threshold': thr, 'criterion': j},
        allow_nan=False), encoding='utf-8')


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        edges = np.array(data['bin_edges'], dtype=float)
        counts = np.array(data['counts'], dtype=float)
        if edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1 or len(counts) < 1:
            return out('INVALID_INPUT')
        if np.any(counts < 0) or not np.all(np.isfinite(counts)) or not np.all(np.isfinite(edges)):
            return out('INVALID_INPUT')
    except Exception:
        return out('INVALID_INPUT')
    B = len(counts)
    x = (edges[:-1] + edges[1:]) / 2.0
    total = counts.sum()
    if total <= 0 or B < 2:
        return out('NO_VALID_SPLIT')
    pos = (counts > 0).astype(int)
    cpos = np.cumsum(pos)
    tp = cpos[-1]
    J = []
    for s in range(B - 1):
        if cpos[s] < 2 or tp - cpos[s] < 2:
            J.append(math.inf)
            continue
        terms = 0.0
        ok = True
        for w, xx in ((counts[:s + 1], x[:s + 1]), (counts[s + 1:], x[s + 1:])):
            n = w.sum()
            m = (w * xx).sum() / n
            v = (w * (xx - m) ** 2).sum() / n
            if not (v > 0) or not math.isfinite(v):
                ok = False
                break
            P = n / total
            terms += 2 * P * math.log(math.sqrt(v)) - 2 * P * math.log(P)
        J.append(1 + terms if ok else math.inf)
    jmin = min(J)
    if not math.isfinite(jmin):
        return out('NO_VALID_SPLIT')
    for s, j in enumerate(J):
        if j <= jmin + 1e-12:
            return out('OK', s, float(edges[s + 1]), float(j))


if __name__ == '__main__':
    main()
