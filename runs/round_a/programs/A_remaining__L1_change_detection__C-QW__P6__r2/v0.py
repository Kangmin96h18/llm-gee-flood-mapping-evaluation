import json
import math
from pathlib import Path

import numpy as np


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate(data):
    """Return True if the input satisfies the structural contract."""
    if not isinstance(data, dict):
        return False
    for key in ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k'):
        if key not in data:
            return False
    pre = data['pre_db']
    post = data['post_db']
    jrc = data['jrc_known']
    perm = data['permanent']
    k = data['k']
    for lst in (pre, post, jrc, perm):
        if not isinstance(lst, list):
            return False
    n = len(pre)
    if n < 1:
        return False
    if len(post) != n or len(jrc) != n or len(perm) != n:
        return False
    if not _is_number(k) or not math.isfinite(k) or k < 0:
        return False
    for value in pre:
        if value is not None and (not _is_number(value) or not math.isfinite(value)):
            return False
    for value in post:
        if value is not None and (not _is_number(value) or not math.isfinite(value)):
            return False
    for value in jrc:
        if not isinstance(value, bool):
            return False
    for value in perm:
        if not isinstance(value, bool):
            return False
    return True


def _invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    }


def solve(data):
    if not _validate(data):
        return _invalid_result()

    pre = data['pre_db']
    post = data['post_db']
    jrc = data['jrc_known']
    perm = data['permanent']
    k = float(data['k'])
    n_pixels = len(pre)

    diffs = [float(post[i]) - float(pre[i])
             for i in range(n_pixels)
             if pre[i] is not None and post[i] is not None]
    n = len(diffs)

    if n == 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * n_pixels,
        }

    arr = np.asarray(diffs, dtype=float)
    mu = float(arr.mean())
    sigma = float(arr.std(ddof=0))  # population standard deviation
    threshold = float(mu - k * sigma)

    flood = []
    for i in range(n_pixels):
        if pre[i] is None or post[i] is None or not jrc[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(int(0))
        else:
            d = float(post[i]) - float(pre[i])
            flood.append(int(1) if d < threshold else int(0))

    return {
        'status': 'OK',
        'n': int(n),
        'mean': mu,
        'std': sigma,
        'threshold': threshold,
        'flood': flood,
    }


def main():
    in_path = Path('input.json')
    out_path = Path('result.json')
    try:
        data = json.loads(in_path.read_text(encoding='utf-8'))
    except Exception:
        result = _invalid_result()
    else:
        try:
            result = solve(data)
        except Exception:
            result = _invalid_result()
    out_path.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
