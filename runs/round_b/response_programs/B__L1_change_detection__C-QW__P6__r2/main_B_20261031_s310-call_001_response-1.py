
import json, math

def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def compute(data):
    if not isinstance(data, dict):
        return None
    for key in ('pre_db', 'post_db', 'jrc_known', 'permanent', 'k'):
        if key not in data:
            return None
    pre, post, known, perm, k = data['pre_db'], data['post_db'], data['jrc_known'], data['permanent'], data['k']
    if not all(isinstance(v, (list, tuple)) for v in (pre, post, known, perm)):
        return None
    N = len(pre)
    if not (len(post) == N and len(known) == N and len(perm) == N):
        return None
    if not _is_number(k) or k < 0:
        return None
    for v in list(pre) + list(post):
        if v is not None and not _is_number(v):
            return None
    for v in list(known) + list(perm):
        if not isinstance(v, bool):
            return None
    diffs = [float(post[i]) - float(pre[i]) for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(diffs)
    if n == 0:
        return {'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None, 'std': None, 'threshold': None, 'flood': [None] * N}
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(var)
    T = mean - float(k) * std
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        elif (float(post[i]) - float(pre[i])) < T:
            flood.append(1)
        else:
            flood.append(0)
    return {'status': 'OK', 'n': int(n), 'mean': float(mean), 'std': float(std), 'threshold': float(T), 'flood': flood}

case1 = {'pre_db': [-20, -20, -20, -20, -20, None],
         'post_db': [-19, -20, -21, -30, -19, -25],
         'jrc_known': [True] * 6,
         'permanent': [False, True, False, False, True, False],
         'k': 1}
case2 = {'pre_db': [None, -10], 'post_db': [-20, None], 'jrc_known': [True, True], 'permanent': [False, False], 'k': 2}
case3 = {'pre_db': [-10, -10], 'post_db': [-20, -20], 'jrc_known': [True, True], 'permanent': [False, False], 'k': -1}
case4 = {'pre_db': [-10], 'post_db': [-20, -20], 'jrc_known': [True], 'permanent': [False], 'k': 1}
case5 = {'pre_db': [-10], 'post_db': [-20], 'jrc_known': [1], 'permanent': [False], 'k': 1}
case6 = {'pre_db': [-10], 'post_db': [-20], 'jrc_known': [True], 'permanent': [False], 'k': 0}
out = {'c1': compute(case1), 'c2': compute(case2), 'c3': compute(case3), 'c4': compute(case4), 'c5': compute(case5), 'c6': compute(case6)}
json.dumps(out, allow_nan=False)
