import json
import math
from pathlib import Path
import numpy as np


def write_result(result):
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False),
        encoding='utf-8'
    )


def write_invalid():
    write_result({
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    })


def is_valid_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_invalid()
        return

    if not isinstance(data, dict):
        write_invalid()
        return

    required_keys = {'pre_db', 'post_db', 'jrc_known', 'permanent', 'k'}
    if not required_keys.issubset(data.keys()):
        write_invalid()
        return

    pre_db = data['pre_db']
    post_db = data['post_db']
    jrc_known = data['jrc_known']
    permanent = data['permanent']
    k = data['k']

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        write_invalid()
        return

    N = len(pre_db)
    if N < 1 or not (len(post_db) == len(jrc_known) == len(permanent) == N):
        write_invalid()
        return

    if not is_valid_number(k) or k < 0:
        write_invalid()
        return

    for i in range(N):
        if not isinstance(jrc_known[i], bool) or not isinstance(permanent[i], bool):
            write_invalid()
            return
        if pre_db[i] is not None and not is_valid_number(pre_db[i]):
            write_invalid()
            return
        if post_db[i] is not None and not is_valid_number(post_db[i]):
            write_invalid()
            return

    diffs = [
        float(post_db[i]) - float(pre_db[i])
        for i in range(N)
        if pre_db[i] is not None and post_db[i] is not None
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

    arr = np.asarray(diffs, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=0))
    threshold_val = float(mean_val - float(k) * std_val)

    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or not jrc_known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            d = float(post_db[i]) - float(pre_db[i])
            flood.append(1 if d < threshold_val else 0)

    write_result({
        'status': 'OK',
        'n': int(n),
        'mean': mean_val,
        'std': std_val,
        'threshold': threshold_val,
        'flood': flood,
    })


if __name__ == '__main__':
    main()
