import json
import math
import sys
from pathlib import Path


def _is_number(x):
    """True for JSON numbers (int/float), excluding booleans."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_bool(x):
    return isinstance(x, bool)


def validate(data):
    """Return True if the input matches the valid-input contract."""
    if not isinstance(data, dict):
        return False
    for key in ('pre_db', 'post_db', 'jrc_known', 'permanent'):
        if key not in data or not isinstance(data[key], list):
            return False
    if 'k' not in data or not _is_number(data['k']):
        return False
    k = float(data['k'])
    if not math.isfinite(k) or k < 0.0:
        return False
    n_pixels = len(data['pre_db'])
    if n_pixels < 1:
        return False
    for key in ('post_db', 'jrc_known', 'permanent'):
        if len(data[key]) != n_pixels:
            return False
    for v in list(data['pre_db']) + list(data['post_db']):
        if v is None:
            continue
        if not _is_number(v) or not math.isfinite(float(v)):
            return False
    for v in list(data['jrc_known']) + list(data['permanent']):
        if not _is_bool(v):
            return False
    return True


def compute(data):
    pre = data['pre_db']
    post = data['post_db']
    jrc = data['jrc_known']
    perm = data['permanent']
    k = float(data['k'])
    n_pixels = len(pre)

    # Statistics domain: pixels with both pre and post observed.
    diffs = []
    for i in range(n_pixels):
        if pre[i] is not None and post[i] is not None:
            diffs.append(float(post[i]) - float(pre[i]))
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

    # Mean and population standard deviation (divide by n), computed with
    # exact summation for numerical robustness.
    mean = math.fsum(diffs) / n
    var = math.fsum((d - mean) ** 2 for d in diffs) / n
    if not math.isfinite(var) or var < 0.0:
        var = max(var, 0.0)
    std = math.sqrt(var)
    threshold = mean - k * std

    # Classify every pixel in input order.
    flood = []
    for i in range(n_pixels):
        if pre[i] is None or post[i] is None or not jrc[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            d = float(post[i]) - float(pre[i])
            flood.append(1 if d < threshold else 0)

    # Final safety net: never emit NaN or Infinity.
    if not math.isfinite(mean) or not math.isfinite(std) or not math.isfinite(threshold):
        return {
            'status': 'INVALID_INPUT',
            'n': None,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': None,
        }

    return {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
        'flood': flood,
    }


def invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    }


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        if validate(data):
            result = compute(data)
        else:
            result = invalid_result()
    except Exception:
        result = invalid_result()

    try:
        text = json.dumps(result, allow_nan=False)
    except Exception:
        text = json.dumps(invalid_result(), allow_nan=False)
    Path('result.json').write_text(text, encoding='utf-8')
    sys.exit(0)


if __name__ == '__main__':
    main()