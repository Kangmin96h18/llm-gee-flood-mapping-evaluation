import json
import math
from pathlib import Path


def is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required_keys = {'pre_db', 'post_db', 'jrc_known', 'permanent', 'k'}
    if not required_keys.issubset(data.keys()):
        return False

    pre_db = data['pre_db']
    post_db = data['post_db']
    jrc_known = data['jrc_known']
    permanent = data['permanent']
    k = data['k']

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return False

    n_total = len(pre_db)
    if n_total < 1 or any(len(lst) != n_total for lst in (post_db, jrc_known, permanent)):
        return False

    if not is_finite_number(k) or k < 0:
        return False

    for x in pre_db:
        if x is not None and not is_finite_number(x):
            return False
    for x in post_db:
        if x is not None and not is_finite_number(x):
            return False
    for x in jrc_known:
        if not isinstance(x, bool):
            return False
    for x in permanent:
        if not isinstance(x, bool):
            return False

    return True


def solve():
    try:
        raw_text = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw_text)
    except Exception:
        data = None

    if not validate_input(data):
        result = {
            'status': 'INVALID_INPUT',
            'n': None,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': None,
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    pre_db = data['pre_db']
    post_db = data['post_db']
    jrc_known = data['jrc_known']
    permanent = data['permanent']
    k = float(data['k'])
    n_total = len(pre_db)

    diffs = [
        float(post) - float(pre)
        for pre, post in zip(pre_db, post_db)
        if pre is not None and post is not None
    ]
    n = len(diffs)

    if n == 0:
        result = {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * n_total,
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(variance)
    threshold = mean - k * std

    flood = []
    for pre, post, known, perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not known:
            flood.append(None)
        elif perm:
            flood.append(0)
        elif (float(post) - float(pre)) < threshold:
            flood.append(1)
        else:
            flood.append(0)

    result = {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
        'flood': flood,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    solve()
