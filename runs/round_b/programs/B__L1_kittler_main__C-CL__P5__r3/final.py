import json, math
from pathlib import Path

def out(status, s=None, t=None, c=None):
    Path('result.json').write_text(json.dumps({'status': status, 'split_index': s, 'threshold': t, 'criterion': c}, allow_nan=False), encoding='utf-8')

def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = [float(v) for v in d['bin_edges']]
        counts = [float(v) for v in d['counts']]
        if len(edges) != len(counts) + 1 or len(counts) < 1 or any(c < 0 or not math.isfinite(c) for c in counts):
            return out('INVALID_INPUT')
    except Exception:
        return out('INVALID_INPUT')
    B = len(counts)
    x = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    total = math.fsum(counts)
    if total <= 0:
        return out('NO_VALID_SPLIT')
    res = []
    for s in range(B - 1):
        L = counts[:s + 1]; R = counts[s + 1:]
        if sum(1 for c in L if c > 0) < 2 or sum(1 for c in R if c > 0) < 2:
            continue
        J = 1.0
        ok = True
        for cs, xs in ((L, x[:s + 1]), (R, x[s + 1:])):
            n = math.fsum(cs)
            m = math.fsum(c * v for c, v in zip(cs, xs)) / n
            var = math.fsum(c * (v - m) ** 2 for c, v in zip(cs, xs)) / n
            P = n / total
            if not (var > 0) or not (P > 0):
                ok = False; break
            J += 2 * P * math.log(math.sqrt(var)) - 2 * P * math.log(P)
        if ok and math.isfinite(J):
            res.append((s, J))
    if not res:
        return out('NO_VALID_SPLIT')
    jm = min(j for _, j in res)
    for s, j in res:
        if j <= jm + 1e-12:
            return out('OK', s, edges[s + 1], j)

main()
