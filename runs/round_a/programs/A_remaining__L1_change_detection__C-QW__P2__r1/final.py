import json
import math
from pathlib import Path


def write_invalid():
    result = {
        'status': 'INVALID_INPUT',
        'n': None,
        'mean': None,
        'std': None,
        'threshold': None,
        'flood': None
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_invalid()
        return

    # Extract fields
    try:
        pre_db = data['pre_db']
        post_db = data['post_db']
        jrc_known = data['jrc_known']
        permanent = data['permanent']
        k = data['k']
    except (KeyError, TypeError):
        write_invalid()
        return

    # Validate types: first four must be lists
    if not isinstance(pre_db, list) or not isinstance(post_db, list) or \
       not isinstance(jrc_known, list) or not isinstance(permanent, list):
        write_invalid()
        return

    N = len(pre_db)

    # Validate same length
    if len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
        write_invalid()
        return

    # Validate k: finite number >= 0
    if isinstance(k, bool) or not isinstance(k, (int, float)):
        write_invalid()
        return
    if math.isnan(k) or math.isinf(k) or k < 0:
        write_invalid()
        return

    # Validate jrc_known and permanent are booleans
    for i in range(N):
        if not isinstance(jrc_known[i], bool):
            write_invalid()
            return
        if not isinstance(permanent[i], bool):
            write_invalid()
            return

    # Compute statistics domain: pixels where both pre_db and post_db are not null
    diffs = []
    for i in range(N):
        if pre_db[i] is not None and post_db[i] is not None:
            diffs.append(post_db[i] - pre_db[i])

    n = len(diffs)

    if n == 0:
        flood = [None] * N
        result = {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': flood
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # Compute mean and population standard deviation
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / n
    std_d = math.sqrt(var_d)
    threshold = mean_d - k * std_d

    # Classify each pixel in input order
    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or jrc_known[i] is False:
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            d = post_db[i] - pre_db[i]
            if d < threshold:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        'status': 'OK',
        'n': n,
        'mean': mean_d,
        'std': std_d,
        'threshold': threshold,
        'flood': flood
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
