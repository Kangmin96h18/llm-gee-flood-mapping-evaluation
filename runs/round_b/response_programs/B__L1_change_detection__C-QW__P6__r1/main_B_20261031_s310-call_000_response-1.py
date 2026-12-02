
import json, math

def compute(data):
    pre, post, known, perm, k = data['pre_db'], data['post_db'], data['jrc_known'], data['permanent'], data['k']
    N = len(pre)
    diffs = [post[i]-pre[i] for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(diffs)
    if n == 0:
        return {'status':'NO_VALID_PIXELS','n':0,'mean':None,'std':None,'threshold':None,'flood':[None]*N}
    mu = math.fsum(diffs)/n
    var = math.fsum((d-mu)**2 for d in diffs)/n
    sigma = math.sqrt(var)
    T = mu - k*sigma
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        elif post[i]-pre[i] < T:
            flood.append(1)
        else:
            flood.append(0)
    return {'status':'OK','n':n,'mean':mu,'std':sigma,'threshold':T,'flood':flood}

# Reconstruction of public check 1: 6 pixels, one missing pre, one permanent water, k=1
d1 = {
  'pre_db':  [-20, -25, -15, -30, None, -18],
  'post_db': [-19, -24, -35, -35, -20,  -17],
  'jrc_known': [True, True, True, True, True, True],
  'permanent': [False, False, True, False, False, False],
  'k': 1
}
r1 = compute(d1)
print(json.dumps(r1))

# Check 2: no pixel valid on both dates
d2 = {
  'pre_db':  [None, -20],
  'post_db': [-25, None],
  'jrc_known': [True, True],
  'permanent': [False, False],
  'k': 2
}
print(json.dumps(compute(d2)))

# Unknown jrc case -> null even if valid D and below threshold
d3 = {
  'pre_db':  [-20, -25, -10],
  'post_db': [-40, -24, -10],
  'jrc_known': [False, True, True],
  'permanent': [False, False, False],
  'k': 0
}
r3 = compute(d3)
print(json.dumps(r3))

# verify against expected flood [0,0,0,1,0,None] for check 1
print(r1['flood'] == [0,0,0,1,0,None], r1['n'] == 5)
