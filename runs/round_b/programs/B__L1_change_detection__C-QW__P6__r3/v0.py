import json
import math
from pathlib import Path

try:
    import numpy as _np
except Exception:  # pragma: no cover - numpy is expected to be available
    _np = None


def _invalid():
    return {
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    }


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _mean_std(diffs):
    """Population mean and standard deviation (divide by n)."""
    if _np is not None:
        arr = _np.asarray(diffs, dtype='float64')
        return float(_np.mean(arr)), float(_np.std(arr))
    n = len(diffs)
    mu = math.fsum(diffs) / n
    var = math.fsum((d - mu) ** 2 for d in diffs) / n
    return float(mu), float(math.sqrt(var))


def solve(data):
    if not isinstance(data, dict):
        return _invalid()

    for key in ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k'):
        if key not in data:
            return _invalid()

    pre = data['pre_db']
    post = data['post_db']
    known = data['jrc_known']
    perm = data['permanent']
    k = data['k']

    # All four lists must be lists of the same length N >= 1.
    for lst in (pre, post, known, perm):
        if not isinstance(lst, list) or len(lst) < 1:
            return _invalid()
    n_total = len(pre)
    if len(post) != n_total or len(known) != n_total or len(perm) != n_total:
        return _invalid()

    # k must be a finite number >= 0.
    if not _is_finite_number(k) or k < 0:
        return _invalid()

    # Backscatter values must be finite numbers or null.
    for v in pre:
        if v is not None and not _is_finite_number(v):
            return _invalid()
    for v in post:
        if v is not None and not _is_finite_number(v):
            return _invalid()

    # Masks must be strict booleans.
    for m in known:
        if not isinstance(m, bool):
            return _invalid()
    for m in perm:
        if not isinstance(m, bool):
            return _invalid()

    # Statistics domain: both observations present (ignore masks).
    diffs = [float(b) - float(a)
             for a, b in zip(pre, post)
             if a is not None and b is not None]
    n = len(diffs)

    if n == 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * n_total,
        }

    mean, std = _mean_std(diffs)
    threshold = float(mean - float(k) * std)

    flood = []
    for a, b, jk, pm in zip(pre, post, known, perm):
        if a is None or b is None or not jk:
            flood.append(None)
        elif pm:
            flood.append(0)
        elif (float(b) - float(a)) < threshold:
            flood.append(1)
        else:
            flood.append(0)

    return {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
        'flood': flood,
    }


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        data = None

    try:
        result = solve(data)
    except Exception:
        result = _invalid()

    # Ensure plain Python types only, and no NaN/Infinity reaches the file.
    def clean(x):
        if x is None or isinstance(x, bool):
            return x
        if isinstance(x, int):
            return int(x)
        if isinstance(x, float):
            if math.isfinite(x):
                return float(x)
            return None
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    result = clean(result)
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
