import json
import math
from pathlib import Path


def write_result(result):
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


def invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    }


def is_finite_number(val):
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(val)
    )


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_result(invalid_result())
        return

    if not isinstance(data, dict):
        write_result(invalid_result())
        return

    required_keys = {'pre_db', 'post_db', 'jrc_known', 'permanent', 'k'}
    if not required_keys.issubset(data.keys()):
        write_result(invalid_result())
        return

    pre_db = data['pre_db']
    post_db = data['post_db']
    jrc_known = data['jrc_known']
    permanent = data['permanent']
    k = data['k']

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        write_result(invalid_result())
        return

    N = len(pre_db)
    if N < 1 or any(len(lst) != N for lst in (post_db, jrc_known, permanent)):
        write_result(invalid_result())
        return

    if not is_finite_number(k) or k < 0:
        write_result(invalid_result())
        return

    for x in jrc_known:
        if not isinstance(x, bool):
            write_result(invalid_result())
            return

    for x in permanent:
        if not isinstance(x, bool):
            write_result(invalid_result())
            return

    for x in pre_db:
        if x is not None and not is_finite_number(x):
            write_result(invalid_result())
            return

    for x in post_db:
        if x is not None and not is_finite_number(x):
            write_result(invalid_result())
            return

    diffs = [
        float(post) - float(pre)
        for pre, post in zip(pre_db, post_db)
        if pre is not None and post is not None
    ]
    n = len(diffs)

    if n == 0:
        write_result({
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * N,
        })
        return

    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(variance)
    threshold = mean - float(k) * std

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

    write_result({
        'status': 'OK',
        'n': int(n),
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
        'flood': flood,
    })


if __name__ == '__main__':
    main()
