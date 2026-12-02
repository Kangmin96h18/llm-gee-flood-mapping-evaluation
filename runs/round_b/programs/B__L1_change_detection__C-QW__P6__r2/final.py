"""Change detection with a mean-minus-k-standard-deviation threshold.

Reads input.json from the current working directory, computes the difference
D = post_db - pre_db over all pixels valid on both dates, derives
T = mean(D) - k * std(D) (population standard deviation), classifies every
pixel and writes result.json.

Statuses:
  OK                 - at least one pixel valid on both dates
  NO_VALID_PIXELS    - no pixel valid on both dates
  INVALID_INPUT      - malformed / inconsistent input (robustness contract)
"""

import json
import math
from pathlib import Path


def _is_finite_number(x):
    """True for real, finite numbers (bools excluded)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if isinstance(x, float):
        return math.isfinite(x)
    return False


def _validate(data):
    """Return (pre, post, known, perm, k) if valid, otherwise None."""
    if not isinstance(data, dict):
        return None
    for key in ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k'):
        if key not in data:
            return None
    pre = data['pre_db']
    post = data['post_db']
    known = data['jrc_known']
    perm = data['permanent']
    k = data['k']
    if not isinstance(pre, (list, tuple)):
        return None
    if not isinstance(post, (list, tuple)):
        return None
    if not isinstance(known, (list, tuple)):
        return None
    if not isinstance(perm, (list, tuple)):
        return None
    n_list = len(pre)
    if len(post) != n_list or len(known) != n_list or len(perm) != n_list:
        return None
    if not _is_finite_number(k):
        return None
    if float(k) < 0.0 or math.isnan(float(k)):
        return None
    for value in pre:
        if value is not None and not _is_finite_number(value):
            return None
    for value in post:
        if value is not None and not _is_finite_number(value):
            return None
    for value in known:
        if not isinstance(value, bool):
            return None
    for value in perm:
        if not isinstance(value, bool):
            return None
    return pre, post, known, perm, float(k)


def compute(data):
    """Return the result dictionary, or None if the input is invalid."""
    validated = _validate(data)
    if validated is None:
        return None
    pre, post, known, perm, k = validated
    n_list = len(pre)

    # Statistics domain: every pixel valid on both dates, regardless of masks.
    diffs = [float(post[i]) - float(pre[i])
             for i in range(n_list)
             if pre[i] is not None and post[i] is not None]
    n = len(diffs)

    if n == 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * n_list,
        }

    mean = math.fsum(diffs) / n
    variance = math.fsum((d - mean) ** 2 for d in diffs) / n
    if variance < 0.0:
        variance = 0.0
    std = math.sqrt(variance)
    threshold = mean - k * std

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        return None

    flood = []
    for i in range(n_list):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        elif (float(post[i]) - float(pre[i])) < threshold:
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


def _invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None,
    }


def main():
    result = None
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        result = compute(data)
    except Exception:
        result = None
    if result is None:
        result = _invalid_result()
    try:
        text = json.dumps(result, allow_nan=False)
    except Exception:
        result = _invalid_result()
        text = json.dumps(result, allow_nan=False)
    Path('result.json').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
