
import json, math

pre = [-20, -20, -20, -20, -20, None]
post = [-19, -20, -21, -30, -19, -25]
known = [True, True, True, True, True, True]
perm = [False, True, False, False, True, False]
k = 1
N = len(pre)
diffs = [float(post[i]) - float(pre[i]) for i in range(N) if pre[i] is not None and post[i] is not None]
n = len(diffs)
mean = sum(diffs) / n
var = sum((d - mean) ** 2 for d in diffs) / n
std = math.sqrt(var)
T = mean - float(k) * std
code = [None if (pre[i] is None or post[i] is None or not known[i]) else (0 if perm[i] else (1 if (float(post[i]) - float(pre[i])) < T else 0)) for i in range(N)]
res = {'status': 'OK', 'n': int(n), 'mean': float(mean), 'std': float(std), 'threshold': float(T), 'flood': code}
print(json.dumps(res, allow_nan=False))
print(json.dumps({'k0_lt': [d < mean for d in diffs]}))
