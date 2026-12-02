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

    invalid = False

    # All four must be lists
    if not isinstance(pre_db, list) or not isinstance(post_db, list) or \
       not isinstance(jrc_known, list) or not isinstance(permanent, list):
        invalid = True

    if not invalid:
        N = len(pre_db)
        if len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
            invalid = True
        elif N < 1:
            invalid = True

    if not invalid:
        # k must be a finite number >= 0, not a bool
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            invalid = True
        elif math.isnan(k) or math.isinf(k) or k < 0:
            invalid = True

    if not invalid:
        # jrc_known and permanent must be strictly boolean
        for i in range(N):
            if not isinstance(jrc_known[i], bool):
                invalid = True
                break
            if not isinstance(permanent[i], bool):
                invalid = True
                break

    if invalid:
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

    # Gather differences for the statistics domain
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

    # Population mean and standard deviation
    mean_d = sum(diffs) / n
    variance = sum((d - mean_d) ** 2 for d in diffs) / n
    std_d = math.sqrt(variance)
    threshold = mean_d - float(k) * std_d

    # Classify each pixel in input order
    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or jrc_known[i] is False:
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            d = float(post_db[i]) - float(pre_db[i])
            if d < threshold:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        'status': 'OK',
        'n': int(n),
        'mean': float(mean_d),
        'std': float(std_d),
        'threshold': float(threshold),
        'flood': flood
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
