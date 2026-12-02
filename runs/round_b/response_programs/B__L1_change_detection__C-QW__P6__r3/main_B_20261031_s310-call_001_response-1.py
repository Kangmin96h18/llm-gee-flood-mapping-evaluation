
import math, json
pre  = [-20.0, -22.0, None, -19.0, -21.0, -25.0]
post = [-19.0, -21.5, -10.0, -25.0, -20.5, -24.0]
known = [True, True, True, True, True, True]
perm  = [False, False, False, False, True, False]
k = 1
diffs = [post[i]-pre[i] for i in range(6) if pre[i] is not None and post[i] is not None]
n = len(diffs)
mu = sum(diffs)/n
sd = math.sqrt(sum((d-mu)**2 for d in diffs)/n)
T = mu - k*sd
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
print(json.dumps({'n': n, 'mean': mu, 'std': sd, 'T': T, 'flood': flood}))
