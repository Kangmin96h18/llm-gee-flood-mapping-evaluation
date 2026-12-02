import json, math
from pathlib import Path

def write(r):
    Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')

def out(status, s=None, t=None, j=None):
    write({'status': status, 'split_index': s, 'threshold': t, 'criterion': j})

def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        e = [float(v) for v in d['bin_edges']]
        c = [float(v) for v in d['counts']]
        if len(e) != len(c) + 1 or len(c) < 1 or any(v < 0 or not math.isfinite(v) for v in c):
            return out('INVALID_INPUT')
    except Exception:
        return out('INVALID_INPUT')
    B = len(c)
    x = [(e[i] + e[i + 1]) / 2 for i in range(B)]
    total = math.fsum(c)
    if total <= 0:
        return out('NO_VALID_SPLIT')
    best = []
    for s in range(B - 1):
        a, b = c[:s + 1], c[s + 1:]
        if sum(v > 0 for v in a) < 2 or sum(v > 0 for v in b) < 2:
            continue
        J = 1.0
        ok = True
        for cc, xx in ((a, x[:s + 1]), (b, x[s + 1:])):
            n = math.fsum(cc)
            P = n / total
            m = math.fsum(p * q for p, q in zip(cc, xx)) / n
            var = math.fsum(p * (q - m) ** 2 for p, q in zip(cc, xx)) / n
            if not (var > 0) or P <= 0:
                ok = False
                break
            J += 2 * P * math.log(math.sqrt(var)) - 2 * P * math.log(P)
        if ok and math.isfinite(J):
            best.append((s, J))
    if not best:
        return out('NO_VALID_SPLIT')
    jm = min(j for _, j in best)
    for s, j in best:
        if j <= jm + 1e-12:
            return out('OK', s, e[s + 1], j)

main()
