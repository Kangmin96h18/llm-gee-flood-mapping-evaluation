
import json, math

def is_finite_number(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if isinstance(x, float):
        return math.isfinite(x)
    return False

def solve(data):
    keys = ['pre_db', 'post_db', 'jrc_known', 'permanent']
    for key in keys:
        if key not in data or not isinstance(data[key], list):
            return {'status': 'INVALID_INPUT'}
    lengths = set(len(data[key]) for key in keys)
    if len(lengths) != 1:
        return {'status': 'INVALID_INPUT'}
    N = sorted(lengths)[0]
    if N < 1:
        return {'status': 'INVALID_INPUT'}
    k = data.get('k')
    if not is_finite_number(k) or k < 0:
        return {'status': 'INVALID_INPUT'}
    for key in ['jrc_known', 'permanent']:
        if not all(isinstance(v, bool) for v in data[key]):
            return {'status': 'INVALID_INPUT'}
    for key in ['pre_db', 'post_db']:
        if not all(v is None or is_finite_number(v) for v in data[key]):
            return {'status': 'INVALID_INPUT'}
    pre, post = data['pre_db'], data['post_db']
    jrc, perm = data['jrc_known'], data['permanent']
    diffs = [post[i] - pre[i] for i in range(N)
             if pre[i] is not None and post[i] is not None]
    n = len(diffs)
    if n == 0:
        return {'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None,
                'std': None, 'threshold': None, 'flood': [None] * N}
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(var)
    threshold = mean - k * std
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not jrc[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        elif (post[i] - pre[i]) < threshold:
            flood.append(1)
        else:
            flood.append(0)
    return {'status': 'OK', 'n': n, 'mean': mean, 'std': std,
            'threshold': threshold, 'flood': flood}

inp1 = {
    'pre_db':   [-20, -15, -25, -10, -18, None],
    'post_db':  [-25, -14, -30, -9,  -18, -20],
    'jrc_known':[True, True, True, True, True, True],
    'permanent':[False, False, False, False, True, False],
    'k': 1,
}
print(json.dumps(solve(inp1)))

inp2 = {
    'pre_db':   [None, -10, None],
    'post_db':  [-20, None, None],
    'jrc_known':[True, True, True],
    'permanent':[False, False, False],
    'k': 2,
}
print(json.dumps(solve(inp2)))

inp3 = {
    'pre_db':   [-20],
    'post_db':  [-25],
    'jrc_known':[True],
    'permanent':[False],
    'k': 1.5,
}
print(json.dumps(solve(inp3)))

# jrc_known false masks even if permanent true
inp4 = {
    'pre_db':   [-20, -12],
    'post_db':  [-30, -13],
    'jrc_known':[False, True],
    'permanent':[True, False],
    'k': 0,
}
print(json.dumps(solve(inp4)))

print(json.dumps(solve({'pre_db':[1],'post_db':[1,2],'jrc_known':[True],'permanent':[False],'k':1})))
print(json.dumps(solve({'pre_db':[1],'post_db':[2],'jrc_known':[True],'permanent':[False],'k':-0.5})))
print(json.dumps(solve({'pre_db':[1],'post_db':[2],'jrc_known':[1],'permanent':[False],'k':1})))
print(json.dumps(solve({'pre_db':[1],'post_db':[2],'jrc_known':[True],'permanent':[None],'k':1})))
print(json.dumps(solve({'pre_db':[1],'post_db':[2],'jrc_known':[True],'permanent':[False],'k':True})))
print(json.dumps(solve({'pre_db':[],'post_db':[],'jrc_known':[],'permanent':[],'k':1})))
