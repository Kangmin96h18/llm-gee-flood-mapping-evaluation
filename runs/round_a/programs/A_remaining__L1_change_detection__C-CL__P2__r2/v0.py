import json
import math
from pathlib import Path

import numpy as np


def write(obj):
    Path('result.json').write_text(json.dumps(obj, allow_nan=False), encoding='utf-8')


def invalid():
    write({'status': 'INVALID_INPUT', 'n': None, 'mean': None, 'std': None,
           'threshold': None, 'flood': None})


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        pre = data['pre_db']
        post = data['post_db']
        known = data['jrc_known']
        perm = data['permanent']
        k = data['k']
    except Exception:
        invalid()
        return
    try:
        N = len(pre)
        if not (len(post) == N and len(known) == N and len(perm) == N) or N < 1:
            invalid()
            return
        if not isnum(k) or k < 0:
            invalid()
            return
        for m in (known, perm):
            for v in m:
                if not isinstance(v, bool):
                    invalid()
                    return
        for arr in (pre, post):
            for v in arr:
                if v is not None and not isnum(v):
                    invalid()
                    return
    except Exception:
        invalid()
        return

    valid = [pre[i] is not None and post[i] is not None for i in range(N)]
    idx = [i for i in range(N) if valid[i]]
    n = len(idx)
    if n == 0:
        write({'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None, 'std': None,
               'threshold': None, 'flood': [None] * N})
        return
    D = np.array([float(post[i]) - float(pre[i]) for i in idx], dtype=np.float64)
    mu = float(D.mean())
    sd = float(np.sqrt(np.mean((D - mu) ** 2)))
    T = mu - float(k) * sd
    flood = []
    for i in range(N):
        if not valid[i] or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            d = float(post[i]) - float(pre[i])
            flood.append(1 if d < T else 0)
    write({'status': 'OK', 'n': int(n), 'mean': mu, 'std': sd,
           'threshold': float(T), 'flood': flood})


if __name__ == '__main__':
    main()
