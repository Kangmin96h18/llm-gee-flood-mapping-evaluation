import json
from pathlib import Path
import numpy as np


def write(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def invalid():
    write({'status': 'INVALID_INPUT', 'n': None, 'mean': None, 'std': None,
           'threshold': None, 'flood': None})


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        pre = data['pre_db']
        post = data['post_db']
        known = data['jrc_known']
        perm = data['permanent']
        k = data['k']
        N = len(pre)
        if not (len(post) == len(known) == len(perm) == N):
            return invalid()
        if any(not isinstance(x, bool) for x in known) or any(not isinstance(x, bool) for x in perm):
            return invalid()
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not np.isfinite(k) or k < 0:
            return invalid()
    except Exception:
        return invalid()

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
            flood.append(1 if (float(post[i]) - float(pre[i])) < T else 0)
    write({'status': 'OK', 'n': int(n), 'mean': mu, 'std': sd,
           'threshold': float(T), 'flood': flood})


if __name__ == '__main__':
    main()
