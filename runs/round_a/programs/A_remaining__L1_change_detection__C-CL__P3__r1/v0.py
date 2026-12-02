import json
import math
from pathlib import Path


def invalid():
    return {'status': 'INVALID_INPUT', 'n': None, 'mean': None,
            'std': None, 'threshold': None, 'flood': None}


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def compute(data):
    try:
        pre = data['pre_db']
        post = data['post_db']
        known = data['jrc_known']
        perm = data['permanent']
        k = data['k']
    except Exception:
        return invalid()
    if not (isinstance(pre, list) and isinstance(post, list)
            and isinstance(known, list) and isinstance(perm, list)):
        return invalid()
    N = len(pre)
    if not (len(post) == N and len(known) == N and len(perm) == N):
        return invalid()
    if not is_num(k) or k < 0:
        return invalid()
    for v in known + perm:
        if not isinstance(v, bool):
            return invalid()
    for v in pre + post:
        if v is not None and not is_num(v):
            return invalid()

    idx = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(idx)
    if n == 0:
        return {'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None,
                'std': None, 'threshold': None, 'flood': [None] * N}
    D = {i: float(post[i]) - float(pre[i]) for i in idx}
    vals = [D[i] for i in idx]
    mu = math.fsum(vals) / n
    var = math.fsum((v - mu) ** 2 for v in vals) / n
    sd = math.sqrt(var)
    T = mu - k * sd
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if D[i] < T else 0)
    return {'status': 'OK', 'n': n, 'mean': float(mu), 'std': float(sd),
            'threshold': float(T), 'flood': flood}


if __name__ == '__main__':
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = compute(data)
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
