"""Change detection with a mean-minus-k-standard-deviation threshold.

Reads input.json from the current working directory and writes result.json.
Uses only the Python standard library.
"""

import json
import math
from pathlib import Path


def write_result(result):
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')


def invalid_input():
    write_result({
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    })


def is_finite_number(x):
    """True for int/float (not bool) that is finite."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if isinstance(x, float):
        return math.isfinite(x)
    return False


def classify(pre, post, jrc, perm, threshold, n_pixels):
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
    return flood


def solve(data):
    """Return the result dictionary, or None if the input is invalid."""
    if not isinstance(data, dict):
        return None

    keys = ['pre_db', 'post_db', 'jrc_known', 'permanent']
    for key in keys:
        if key not in data or not isinstance(data[key], list):
            return None

    lengths = set(len(data[key]) for key in keys)
    if len(lengths) != 1:
        return None
    n_pixels = min(lengths)
    if n_pixels < 1:
        return None

    k = data.get('k')
    if not is_finite_number(k) or k < 0:
        return None

    for key in ('jrc_known', 'permanent'):
        for value in data[key]:
            if not isinstance(value, bool):
                return None

    for key in ('pre_db', 'post_db'):
        for value in data[key]:
            if value is not None and not is_finite_number(value):
                return None

    pre = data['pre_db']
    post = data['post_db']
    jrc = data['jrc_known']
    perm = data['permanent']

    # Statistics domain: pixels valid on both dates, regardless of masks.
    diffs = [float(post[i]) - float(pre[i]) for i in range(n_pixels)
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

    total = 0.0
    for d in diffs:
        total += d
    mean = total / n

    var_sum = 0.0
    for d in diffs:
        var_sum += (d - mean) * (d - mean)
    std = math.sqrt(var_sum / n)

    threshold = mean - float(k) * std

    flood = classify(pre, post, jrc, perm, threshold, n_pixels)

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
        invalid_input()
        return

    try:
        result = solve(data)
    except Exception:
        result = None

    if result is None:
        invalid_input()
    else:
        write_result(result)


if __name__ == '__main__':
    main()
