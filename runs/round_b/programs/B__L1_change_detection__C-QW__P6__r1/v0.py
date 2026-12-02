import json
import math
import sys
from pathlib import Path


def is_number(x):
    """True for finite JSON-style numbers (bools are not numbers)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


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
    sys.exit(0)


def main():
    # ---- read input ----------------------------------------------------
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        invalid_input()

    if not isinstance(data, dict):
        invalid_input()

    for field in ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k'):
        if field not in data:
            invalid_input()

    pre = data['pre_db']
    post = data['post_db']
    known = data['jrc_known']
    perm = data['permanent']
    k = data['k']

    # ---- structural validation -----------------------------------------
    for lst in (pre, post, known, perm):
        if not isinstance(lst, list):
            invalid_input()

    n_total = len(pre)
    if len(post) != n_total or len(known) != n_total or len(perm) != n_total:
        invalid_input()

    # k must be a finite number >= 0
    if not is_number(k) or k < 0:
        invalid_input()

    # per-element validation
    for i in range(n_total):
        p = pre[i]
        q = post[i]
        if p is not None and not is_number(p):
            invalid_input()
        if q is not None and not is_number(q):
            invalid_input()
        if not isinstance(known[i], bool):
            invalid_input()
        if not isinstance(perm[i], bool):
            invalid_input()

    # ---- statistics domain: both dates observed -------------------------
    diffs = [float(post[i]) - float(pre[i])
             for i in range(n_total)
             if pre[i] is not None and post[i] is not None]
    n = len(diffs)

    if n == 0:
        write_result({
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'flood': [None] * n_total,
        })
        return

    mu = math.fsum(diffs) / n
    var = math.fsum((d - mu) ** 2 for d in diffs) / n
    sigma = math.sqrt(var)
    threshold = mu - float(k) * sigma

    if not (math.isfinite(mu) and math.isfinite(sigma) and math.isfinite(threshold)):
        invalid_input()

    # ---- classification, in input order ---------------------------------
    flood = []
    for i in range(n_total):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        elif float(post[i]) - float(pre[i]) < threshold:
            flood.append(1)
        else:
            flood.append(0)

    write_result({
        'status': 'OK',
        'n': int(n),
        'mean': float(mu),
        'std': float(sigma),
        'threshold': float(threshold),
        'flood': flood,
    })


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        # Any unexpected problem with malformed input: report INVALID_INPUT.
        try:
            invalid_input()
        except Exception:
            sys.exit(0)
