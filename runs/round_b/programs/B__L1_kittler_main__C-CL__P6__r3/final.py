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
    except Exception:
        nonok('INVALID_INPUT'); return
    B = len(counts)
    if len(edges) != B + 1 or B < 1 or any(c < 0 or not math.isfinite(c) for c in counts):
        nonok('INVALID_INPUT'); return
    x = [(edges[i] + edges[i+1]) / 2 for i in range(B)]
    total = math.fsum(counts)
    if total <= 0:
        nonok('NO_VALID_SPLIT'); return
    best = []
    for s in range(B - 1):
        a = counts[:s+1]; b = counts[s+1:]
        if sum(1 for c in a if c > 0) < 2 or sum(1 for c in b if c > 0) < 2:
            best.append(None); continue
        J = 1.0
        ok = True
        for cs, xs in ((a, x[:s+1]), (b, x[s+1:])):
            n = math.fsum(cs)
            P = n / total
            m = math.fsum(c*v for c, v in zip(cs, xs)) / n
            var = math.fsum(c*(v-m)**2 for c, v in zip(cs, xs)) / n
            if not (var > 0) or P <= 0:
                ok = False; break
            J += 2*P*math.log(math.sqrt(var)) - 2*P*math.log(P)
        best.append(J if ok and math.isfinite(J) else None)
    vals = [j for j in best if j is not None]
    if not vals:
        nonok('NO_VALID_SPLIT'); return
    m = min(vals)
    for s, j in enumerate(best):
        if j is not None and j <= m + 1e-12:
            out({'status': 'OK', 'split_index': s, 'threshold': edges[s+1], 'criterion': j})
            return

main()
