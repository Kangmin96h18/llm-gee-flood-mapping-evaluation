import json
import math
from pathlib import Path


INVALID = {
    'status': 'INVALID_INPUT',
    'n': None,
    'mean': None,
    'std': None,
    'threshold': None,
    'flood': None,
}


def is_real_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def is_bool(value):
    return isinstance(value, bool)


def build_invalid_result():
    return dict(INVALID)


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
    except Exception:
        result = build_invalid_result()
        Path('result.json').write_text(
            json.dumps(result, allow_nan=False), encoding='utf-8'
        )
        return

    # ---- Validate input structure for the optional robustness contract ----
    if not isinstance(data, dict):
        Path('result.json').write_text(
            json.dumps(build_invalid_result(), allow_nan=False), encoding='utf-8'
        )
        return

    required = ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k')
    if any(key not in data for key in required):
        Path('result.json').write_text(
            json.dumps(build_invalid_result(), allow_nan=False), encoding='utf-8'
        )
        return

    pre_db = data['pre_db']
    post_db = data['post_db']
    jrc_known = data['jrc_known']
    permanent = data['permanent']
    k = data['k']

    valid = True

    if not isinstance(pre_db, list) or not isinstance(post_db, list) \
            or not isinstance(jrc_known, list) or not isinstance(permanent, list):
        valid = False

    if valid:
        n_pixels = len(pre_db)
        if len(post_db) != n_pixels or len(jrc_known) != n_pixels \
                or len(permanent) != n_pixels:
            valid = False

    if valid:
        for v in pre_db:
            if v is not None and not is_real_number(v):
                valid = False
                break
        for v in post_db:
            if v is not None and not is_real_number(v):
                valid = False
                break
        for v in jrc_known:
            if not is_bool(v):
                valid = False
                break
        for v in permanent:
            if not is_bool(v):
                valid = False
                break

    if valid:
        if not is_real_number(k) or k < 0:
            valid = False

    if not valid:
        Path('result.json').write_text(
            json.dumps(build_invalid_result(), allow_nan=False), encoding='utf-8'
        )
        return

    # ---- Statistics domain: both dates observed ----
    diffs = []
    stats_mask = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and post is not None:
            stats_mask.append(True)
            diffs.append(float(post) - float(pre))
        else:
            stats_mask.append(False)

    n = len(diffs)

    if n == 0:
        result = {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * len(pre_db),
        }
        Path('result.json').write_text(
            json.dumps(result, allow_nan=False), encoding='utf-8'
        )
        return

    mean = math.fsum(diffs) / n
    variance = math.fsum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(variance)
    threshold = mean - float(k) * std

    flood = []
    for i in range(len(pre_db)):
        pre = pre_db[i]
        post = post_db[i]
        if pre is None or post is None or jrc_known[i] is False:
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            flood.append(1 if d < threshold else 0)

    result = {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
        'flood': flood,
    }
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
