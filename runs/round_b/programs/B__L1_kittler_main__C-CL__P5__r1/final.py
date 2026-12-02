import json, math
from pathlib import Path

def write(r):
    Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')

def main():
    def out(st, s=None, t=None, c=None):
        write({'status': st, 'split_index': s, 'threshold': t, 'criterion': c})
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        e = [float(v) for v in d['bin_edges']]
        n = [float(v) for v in d['counts']]
    except Exception:
        return out('INVALID_INPUT')
    B = len(n)
    if len(e) != B + 1 or B < 1 or any(v < 0 or not math.isfinite(v) for v in n):
        return out('INVALID_INPUT')
    x = [(e[i] + e[i + 1]) / 2 for i in range(B)]
    tot = math.fsum(n)
    if tot <= 0 or B < 2:
        return out('NO_VALID_SPLIT')
    Js = {}
    for s in range(B - 1):
        a = list(range(0, s + 1)); b = list(range(s + 1, B))
        res = []
        ok = True
        for g in (a, b):
            if sum(1 for i in g if n[i] > 0) < 2:
                ok = False; break
            w = math.fsum(n[i] for i in g)
            m = math.fsum(n[i] * x[i] for i in g) / w
            v = math.fsum(n[i] * (x[i] - m) ** 2 for i in g) / w
            if not v > 0:
                ok = False; break
            res.append((w / tot, v))
        if not ok:
            continue
        J = 1.0
        for P, v in res:
            J += 2 * P * 0.5 * math.log(v) - 2 * P * math.log(P)
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        return out('NO_VALID_SPLIT')
    jm = min(Js.values())
    s = min(k for k, v in Js.items() if v <= jm + 1e-12)
    out('OK', s, e[s + 1], Js[s])

main()
