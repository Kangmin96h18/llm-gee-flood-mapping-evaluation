
import numpy as np, math, json
# simulate public check 1 style scenario: 6 pixels, one missing pre, one permanent water, k=1
pre  = [-20.0, -22.0, None, -19.0, -21.0, -25.0]
post = [-19.0, -21.5, -10.0, -25.0, -20.5, -24.0]
known = [True, True, True, True, True, True]
perm  = [False, False, False, False, True, False]
k = 1
diffs = np.array([post[i]-pre[i] for i in range(6) if pre[i] is not None and post[i] is not None], dtype=np.float64)
mu = float(np.mean(diffs)); sd = float(np.std(diffs)); T = mu - k*sd
flood = []
for i in range(6):
    if pre[i] is None or post[i] is None or not known[i]:
        flood.append(None)
    elif perm[i]:
        flood.append(0)
    elif (post[i]-pre[i]) < T:
        flood.append(1)
    else:
        flood.append(0)
print(json.dumps({'n': int(len(diffs)), 'mean': mu, 'std': sd, 'T': T, 'flood': flood}))
