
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
res = {'status': 'OK', 'n': int(n), 'mean': float(mean), 'std': float(std), 'threshold': float(T), 'flood': flood}
print(json.dumps(res, allow_nan=False))
# k = 0 edge: T = mean, strictly-less rule
T0 = mean - 0.0 * std
print(json.dumps({'T0': T0, 'lt': [d < T0 for d in diffs]}))
