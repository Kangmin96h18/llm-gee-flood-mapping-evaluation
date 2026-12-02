import json
import math
import sys
from pathlib import Path

import numpy as np


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate(data):
    """Return (ok, payload) where payload = (pre, post, jrc, perm, k)."""
    if not isinstance(data, dict):
        return False, None
    for key in ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k'):
        if key not in data:
            return False, None

    pre = data['pre_db']
    post = data['post_db']
    jrc = data['jrc_known']
    perm = data['permanent']
    k = data['k']

    for seq in (pre, post, jrc, perm):
        if not isinstance(seq, list):
            return False, None

    n = len(pre)
    if n < 1:
        return False, None
    if len(post) != n or len(jrc) != n or len(perm) != n:
        return False, None

    if not _is_finite_number(k) or k < 0:
        return False, None

    for i in range(n):
        a = pre[i]
        b = post[i]
        if a is not None and not _is_finite_number(a):
            return False, None
        if b is not None and not _is_finite_number(b):
            return False, None
        if not isinstance(jrc[i], bool):
            return False, None
        if not isinstance(perm[i], bool):
            return False, None

    return True, (pre, post, jrc, perm, float(k))


def _write(result):
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')


def _invalid():
    _write({'status': 'INVALID_INPUT', 'n': None, 'mean': None,
            'std': None, 'threshold': None, 'flood': None})


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        _invalid()
        return 0

    try:
        ok, payload = _validate(data)
    except Exception:
        ok, payload = False, None

    if not ok:
        _invalid()
        return 0

    pre, post, jrc, perm, k = payload
    n_pixels = len(pre)

    # Statistics domain: pixels with both observations present,
    # regardless of jrc_known / permanent.
    diffs = [post[i] - pre[i] for i in range(n_pixels)
             if pre[i] is not None and post[i] is not None]
    n = len(diffs)

    if n == 0:
        _write({'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None,
                'std': None, 'threshold': None,
                'flood': [None] * n_pixels})
        return 0

    arr = np.asarray(diffs, dtype=float)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr))  # population standard deviation (ddof=0)
    threshold = mu - k * sigma

    flood = []
    for i in range(n_pixels):
        if pre[i] is None or post[i] is None or not jrc[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        elif (post[i] - pre[i]) < threshold:
            flood.append(1)
        else:
            flood.append(0)

    _write({'status': 'OK', 'n': int(n), 'mean': float(mu),
            'std': float(sigma), 'threshold': float(threshold),
            'flood': flood})
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        try:
            _invalid()
        except Exception:
            pass
        sys.exit(0)
