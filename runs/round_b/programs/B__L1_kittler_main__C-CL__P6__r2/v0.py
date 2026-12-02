import json, math
from pathlib import Path

def out(d):
    Path('result.json').write_text(json.dumps(d, allow_nan=False), encoding='utf-8')

def nonok(st):
    out({'status': st, 'split_index': None, 'threshold': None, 'criterion': None})

def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = [float(v) for v in data['bin_edges']]
        counts = [float(v) for v in data['counts']]
        B = len(counts)
        if len(edges) != B + 1 or B < 1 or any(c < 0 or not math.isfinite(c) for c in counts):
            return nonok('INVALID_INPUT')
    except Exception:
        return nonok('INVALID_INPUT')
    x = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    total = math.fsum(counts)
    if total <= 0:
        return nonok('NO_VALID_SPLIT')
    cands = []
    for s in range(B - 1):
        parts = []
        ok = True
        for lo, hi in ((0, s + 1), (s + 1, B)):
            c = counts[lo:hi]
            if sum(1 for v in c if v > 0) < 2:
                ok = False
                break
            w = math.fsum(c)
            m = math.fsum(ci * xi for ci, xi in zip(c, x[lo:hi])) / w
            var = math.fsum(ci * (xi - m) ** 2 for ci, xi in zip(c, x[lo:hi])) / w
            if not var > 0:
                ok = False
                break
            parts.append((w / total, math.sqrt(var)))
        if not ok:
            continue
        (p0, s0), (p1, s1) = parts
        J = 1 + 2 * (p0 * math.log(s0) + p1 * math.log(s1)) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if math.isfinite(J):
            cands.append((s, J))
    if not cands:
        return nonok('NO_VALID_SPLIT')
    jm = min(j for _, j in cands)
    s = next(s for s, j in cands if j <= jm + 1e-12)
    J = dict(cands)[s]
    out({'status': 'OK', 'split_index': s, 'threshold': edges[s + 1], 'criterion': J})

main()
