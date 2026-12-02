
import json, math

def compute(data):
    pre, post, known, perm, k = data['pre_db'], data['post_db'], data['jrc_known'], data['permanent'], data['k']
    N = len(pre)
    diffs = [post[i]-pre[i] for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(diffs)
    if n == 0:
        return {'status':'NO_VALID_PIXELS','n':0,'mean':None,'std':None,'threshold':None,'flood':[None]*N}
    mu = sum(diffs)/n
    sigma = math.sqrt(sum((d-mu)**2 for d in diffs)/n)
    T = mu - k*sigma
    def cls(i):
        if pre[i] is None or post[i] is None or not known[i]:
            return None
        if perm[i]:
            return 0
        return 1 if post[i]-pre[i] < T else 0
    return {'status':'OK','n':n,'mean':mu,'std':sigma,'threshold':T,'flood':[cls(i) for i in range(N)]}

d1 = {
  'pre_db':  [-20, -25, -15, -30, None, -18],
  'post_db': [-19, -24, -14, -35, -20,  -17],
  'jrc_known': [True, True, True, True, True, True],
  'permanent': [False, False, True, False, False, False],
  'k': 1
}
r1 = compute(d1)
print(json.dumps(r1))
print('match expected:', r1['flood'] == [0,0,0,1,0,None] and r1['n'] == 5 and r1['status'] == 'OK')

# equality-not-flood edge: construct D exactly equal to T with k=0 (T = mu)
d4 = {'pre_db':[0,0,0],'post_db':[1,-1,0],'jrc_known':[True,True,True],'permanent':[False,False,False],'k':0}
print(json.dumps(compute(d4)))
