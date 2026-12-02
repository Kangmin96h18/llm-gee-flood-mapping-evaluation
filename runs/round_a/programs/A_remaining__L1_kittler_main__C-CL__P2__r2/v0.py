import json
import math
from pathlib import Path


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def out(status, s=None, t=None, j=None):
    write({'status': status, 'split_index': s, 'threshold': t, 'criterion': j})


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = [float(v) for v in data['bin_edges']]
        counts = [float(v) for v in data['counts']]
        B = len(counts)
        if B < 1 or len(edges) != B + 1 or any(c < 0 or not math.isfinite(c) for c in counts):
            out('INVALID_INPUT')
            return
    except Exception:
        out('INVALID_INPUT')
        return

    x = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    total = sum(counts)
    if total <= 0:
        out('NO_VALID_SPLIT')
        return

    best = []
    for s in range(B - 1):
        c0 = counts[:s + 1]
        c1 = counts[s + 1:]
        if sum(1 for c in c0 if c > 0) < 2 or sum(1 for c in c1 if c > 0) < 2:
            continue
        n0 = math.fsum(c0)
        n1 = math.fsum(c1)
        m0 = math.fsum(c * v for c, v in zip(c0, x[:s + 1])) / n0
        m1 = math.fsum(c * v for c, v in zip(c1, x[s + 1:])) / n1
        v0 = math.fsum(c * (v - m0) ** 2 for c, v in zip(c0, x[:s + 1])) / n0
        v1 = math.fsum(c * (v - m1) ** 2 for c, v in zip(c1, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        p0 = n0 / (n0 + n1)
        p1 = n1 / (n0 + n1)
        J = 1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if math.isfinite(J):
            best.append((s, J))

    if not best:
        out('NO_VALID_SPLIT')
        return
    jmin = min(j for _, j in best)
    for s, j in best:
        if j <= jmin + 1e-12:
            out('OK', s, edges[s + 1], j)
            return


if __name__ == '__main__':
    main()
