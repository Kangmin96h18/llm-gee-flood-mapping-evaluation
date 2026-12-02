import json, math
pre = [-15, -14, -13, -12, -11, None]
post = [-14, -13, -13, -20, -10, -9]
jrc = [True]*6
perm = [False, False, True, False, False, False]
k = 1.0
diffs = [post[i]-pre[i] for i in range(6) if pre[i] is not None and post[i] is not None]
n = len(diffs)
mu = sum(diffs)/n
sigma = math.sqrt(sum([(d-mu)**2 for d in diffs])/n)
T = mu - k*sigma
flood = [None if (pre[i] is None or post[i] is None or not jrc[i]) else (0 if perm[i] else (1 if post[i]-pre[i] < T else 0)) for i in range(6)]
print(json.dumps({'n': n, 'mean': mu, 'std': sigma, 'threshold': T, 'flood': flood}))