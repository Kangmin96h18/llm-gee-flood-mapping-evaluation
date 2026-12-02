import json
import numpy as np
from pathlib import Path

def write(r):
    Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')

def invalid():
    write({'status': 'INVALID_INPUT', 'n': None, 'mean': None, 'std': None, 'threshold': None, 'flood': None})

def main():
    d = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        pre, post, jk, pm, k = d['pre_db'], d['post_db'], d['jrc_known'], d['permanent'], d['k']
        N = len(pre)
        if not (len(post) == len(jk) == len(pm) == N):
            return invalid()
        if any(not isinstance(x, bool) for x in jk + pm):
            return invalid()
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not np.isfinite(k) or k < 0:
            return invalid()
    except Exception:
        return invalid()
    valid = [pre[i] is not None and post[i] is not None for i in range(N)]
    diffs = [float(post[i]) - float(pre[i]) if valid[i] else None for i in range(N)]
    vals = np.array([x for x in diffs if x is not None], dtype=float)
    n = int(vals.size)
    if n == 0:
        write({'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None, 'std': None, 'threshold': None, 'flood': [None] * N})
        return
    mu = float(vals.mean())
    sd = float(np.sqrt(np.mean((vals - mu) ** 2)))
    T = mu - float(k) * sd
    flood = []
    for i in range(N):
        if not valid[i] or not jk[i]:
            flood.append(None)
        elif pm[i]:
            flood.append(0)
        else:
            flood.append(1 if diffs[i] < T else 0)
    write({'status': 'OK', 'n': n, 'mean': mu, 'std': sd, 'threshold': float(T), 'flood': flood})

main()
