import json
import math
from pathlib import Path


class InvalidInput(Exception):
    pass


def to_value(v):
    """Convert a JSON scalar to float, or None if missing. Raise on bad type."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InvalidInput()
    f = float(v)
    if not math.isfinite(f):
        return None
    return f


def to_mask(v):
    if isinstance(v, bool):
        return v
    raise InvalidInput()


def solve(data):
    if not isinstance(data, dict):
        raise InvalidInput()

    fields = ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k')
    for name in fields:
        if name not in data:
            raise InvalidInput()

    pre_raw = data['pre_db']
    post_raw = data['post_db']
    jrc_raw = data['jrc_known']
    perm_raw = data['permanent']
    k_raw = data['k']

    for lst in (pre_raw, post_raw, jrc_raw, perm_raw):
        if not isinstance(lst, list):
            raise InvalidInput()

    n_pixels = len(pre_raw)
    if n_pixels < 1:
        raise InvalidInput()
    for lst in (post_raw, jrc_raw, perm_raw):
        if len(lst) != n_pixels:
            raise InvalidInput()

    if isinstance(k_raw, bool) or not isinstance(k_raw, (int, float)):
        raise InvalidInput()
    k = float(k_raw)
    if not math.isfinite(k) or k < 0.0:
        raise InvalidInput()

    pre = [to_value(v) for v in pre_raw]
    post = [to_value(v) for v in post_raw]
    jrc = [to_mask(v) for v in jrc_raw]
    perm = [to_mask(v) for v in perm_raw]

    diffs = []
    for i in range(n_pixels):
        a = pre[i]
        b = post[i]
        if a is not None and b is not None:
            diffs.append(b - a)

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

    mean = math.fsum(diffs) / n
    var = math.fsum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(var) if var > 0.0 else 0.0
    threshold = mean - k * std

    flood = []
    for i in range(n_pixels):
        a = pre[i]
        b = post[i]
        if a is None or b is None or not jrc[i]:
            flood.append(None)
            continue
        if perm[i]:
            flood.append(0)
            continue
        d = b - a
        flood.append(1 if d < threshold else 0)

    return {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
        'flood': flood,
    }


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        result = solve(data)
    except InvalidInput:
        result = {
            'status': 'INVALID_INPUT',
            'n': None,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': None,
        }
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
