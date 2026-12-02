import json
import math
from pathlib import Path

def invalid():
    return {'status': 'INVALID_INPUT', 'n': None, 'mean': None, 'std': None, 'threshold': None, 'flood': None}

def solve(data):
    try:
        pre = data['pre_db']; post = data['post_db']
        known = data['jrc_known']; perm = data['permanent']; k = data['k']
        N = len(pre)
        if not (len(post) == N and len(known) == N and len(perm) == N):
            return invalid()
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or k < 0:
            return invalid()
        for lst in (known, perm):
            for v in lst:
                if not isinstance(v, bool):
                    return invalid()
    except Exception:
        return invalid()
    idx = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(idx)
    if n == 0:
        return {'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None, 'std': None, 'threshold': None, 'flood': [None] * N}
    D = {i: float(post[i]) - float(pre[i]) for i in idx}
    vals = list(D.values())
    mu = math.fsum(vals) / n
    sd = math.sqrt(math.fsum((v - mu) ** 2 for v in vals) / n)
    T = mu - k * sd
    flood = []
    for i in range(N):
        if i not in D or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if D[i] < T else 0)
    return {'status': 'OK', 'n': n, 'mean': mu, 'std': sd, 'threshold': T, 'flood': flood}

if __name__ == '__main__':
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    Path('result.json').write_text(json.dumps(solve(data), allow_nan=False), encoding='utf-8')
