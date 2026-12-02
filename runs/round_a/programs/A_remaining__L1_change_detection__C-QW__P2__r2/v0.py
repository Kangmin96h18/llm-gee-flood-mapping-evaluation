import json
import math
from pathlib import Path


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        result = {
            'status': 'INVALID_INPUT',
            'n': None,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': None
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    pre_db = data.get('pre_db')
    post_db = data.get('post_db')
    jrc_known = data.get('jrc_known')
    permanent = data.get('permanent')
    k = data.get('k')

    valid = True

    # All four must be lists
    if not isinstance(pre_db, list) or not isinstance(post_db, list) or \
       not isinstance(jrc_known, list) or not isinstance(permanent, list):
        valid = False

    # Same length and N >= 1
    if valid:
        N = len(pre_db)
        if len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
            valid = False
        if N < 1:
            valid = False

    # k must be a finite number >= 0
    if valid:
        if isinstance(k, bool):
            valid = False
        elif not isinstance(k, (int, float)):
            valid = False
        elif math.isnan(k) or math.isinf(k):
            valid = False
        elif k < 0:
            valid = False

    # jrc_known and permanent must contain only booleans
    if valid:
        for val in jrc_known:
            if not isinstance(val, bool):
                valid = False
                break
    if valid:
        for val in permanent:
            if not isinstance(val, bool):
                valid = False
                break

    if not valid:
        result = {
            'status': 'INVALID_INPUT',
            'n': None,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': None
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    N = len(pre_db)

    # Statistics domain: both pre_db and post_db not null
    diffs = []
    for i in range(N):
        if pre_db[i] is not None and post_db[i] is not None:
            diffs.append(float(post_db[i]) - float(pre_db[i]))

    n = len(diffs)

    if n == 0:
        result = {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * N
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Mean and population standard deviation (divide by n)
    mean_val = sum(diffs) / n
    variance = sum((d - mean_val) ** 2 for d in diffs) / n
    std_val = math.sqrt(variance)
    threshold = mean_val - float(k) * std_val

    # Classify each pixel in input order
    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or jrc_known[i] is False:
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            D = float(post_db[i]) - float(pre_db[i])
            if D < threshold:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean_val),
        'std': float(std_val),
        'threshold': float(threshold),
        'flood': flood
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
