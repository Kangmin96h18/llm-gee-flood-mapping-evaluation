import math

TOL = 1e-12

def exvar(counts, centres, lo, hi):
    n = 0.0
    a = 0.0
    for i in range(lo, hi):
        if counts[i] > 0.0:
            n += counts[i]
            a += counts[i] * centres[i]
    if n <= 0.0:
        return 0.0
    mu = a / n
    vv = 0.0
    for i in range(lo, hi):
        if counts[i] > 0.0:
            d = centres[i] - mu
            vv += counts[i] * d * d
    return vv / n

def fast(counts, bin_edges):
    B = len(counts)
    if B < 2:
        return None
    centres = [0.5*(bin_edges[i]+bin_edges[i+1]) for i in range(B)]
    total = math.fsum(counts)
    if not total > 0.0:
        return None
    left = centres[0]
    right = centres[B-1]
    pn=[0.0]*(B+1); py=[0.0]*(B+1); py2=[0.0]*(B+1); ppos=[0]*(B+1)
    for i in range(B):
        w=counts[i]; y=centres[i]-left
        pn[i+1]=pn[i]+w; py[i+1]=py[i]+w*y; py2[i+1]=py2[i]+w*y*y
        ppos[i+1]=ppos[i]+(1 if w>0.0 else 0)
    qn=[0.0]*(B+1); qz=[0.0]*(B+1); qz2=[0.0]*(B+1)
    for i in range(B-1,-1,-1):
        w=counts[i]; z=right-centres[i]
        qn[i]=qn[i+1]+w; qz[i]=qz[i+1]+w*z; qz2[i]=qz2[i]+w*z*z
    pos=ppos[B]
    cands=[]
    for s in range(B-1):
        k=s+1
        if ppos[k]<2 or pos-ppos[k]<2:
            continue
        n0=pn[k]; n1=qn[k]
        if not (n0>0.0 and n1>0.0):
            continue
        m0=py[k]/n0; m1=qz[k]/n1
        v0=py2[k]/n0-m0*m0; v1=qz2[k]/n1-m1*m1
        if not v0>0.0:
            v0=exvar(counts,centres,0,k)
        if not v1>0.0:
            v1=exvar(counts,centres,k,B)
        if not (v0>0.0 and v1>0.0):
            continue
        p0=n0/total; p1=n1/total
        j=1.0+2.0*(p0*math.log(math.sqrt(v0))+p1*math.log(math.sqrt(v1)))-2.0*(p0*math.log(p0)+p1*math.log(p1))
        if math.isfinite(j):
            cands.append((s,j))
    if not cands:
        return None
    jm=min(j for _,j in cands)
    for s,j in cands:
        if j<=jm+TOL:
            return (s,j)
    return None

def brute(counts, bin_edges):
    B=len(counts)
    if B<2:
        return None
    centres=[0.5*(bin_edges[i]+bin_edges[i+1]) for i in range(B)]
    total=math.fsum(counts)
    if not total>0.0:
        return None
    cands=[]
    for s in range(B-1):
        v0=exvar(counts,centres,0,s+1)
        v1=exvar(counts,centres,s+1,B)
        n0=math.fsum(counts[0:s+1])
        n1=math.fsum(counts[s+1:B])
        pos0=len([1 for i in range(0,s+1) if counts[i]>0.0])
        pos1=len([1 for i in range(s+1,B) if counts[i]>0.0])
        if pos0<2 or pos1<2 or n0<=0.0 or n1<=0.0 or not v0>0.0 or not v1>0.0:
            continue
        p0=n0/total; p1=n1/total
        j=1.0+2.0*(p0*math.log(math.sqrt(v0))+p1*math.log(math.sqrt(v1)))-2.0*(p0*math.log(p0)+p1*math.log(p1))
        if math.isfinite(j):
            cands.append((s,j))
    if not cands:
        return None
    jm=min(j for _,j in cands)
    for s,j in cands:
        if j<=jm+TOL:
            return (s,j)
    return None

print("check1", fast([1,2,3,4],[0,1,2,3,4]), brute([1,2,3,4],[0,1,2,3,4]))
print("check2", fast([0,0,0,0],[0,1,2,3,4]), brute([0,0,0,0],[0,1,2,3,4]))
print("uniform4", fast([1,1,1,1],[0,1,2,3,4]), brute([1,1,1,1],[0,1,2,3,4]))
print("sym6", fast([1,2,3,3,2,1],[0,1,2,3,4,5,6]), brute([1,2,3,3,2,1],[0,1,2,3,4,5,6]))
print("zeros_between", fast([5,0,5,0,5],[0,1,2,3,4,5]), brute([5,0,5,0,5],[0,1,2,3,4,5]))
print("zero_mid", fast([5,5,0,5,5],[0,1,2,3,4,5]), brute([5,5,0,5,5],[0,1,2,3,4,5]))
print("two_bins", fast([3,4],[0,1,2]), brute([3,4],[0,1,2]))
print("frac", fast([0.5,0.0,2.25,7.125,3.5],[10.0,10.5,11.0,11.5,12.0,12.5]), brute([0.5,0.0,2.25,7.125,3.5],[10.0,10.5,11.0,11.5,12.0,12.5]))

state=[987654321]
def rnd():
    state[0]=(state[0]*6364136223846793005+1442695040888963407)%2**64
    return ((state[0]>>33)/2**31)

bad=0; maxdj=0.0; trials=0; nones=0
for t in range(400):
    B=2+int(rnd()*18)
    x=rnd()*5-10
    edges=[x]
    for i in range(B):
        x=x+rnd()*4+1e-3
        edges.append(x)
    mode=rnd()
    counts=[]
    for i in range(B):
        r=rnd()
        if mode<0.3:
            counts.append(0.0 if r<0.4 else r*50)
        elif mode<0.6:
            counts.append(r*r*200)
        else:
            counts.append(int(r*30))
    a=fast(counts,edges)
    b=brute(counts,edges)
    trials+=1
    if (a is None)!=(b is None):
        bad+=1
        print("NONE MISMATCH",counts,edges,a,b)
        break
    if a is None:
        nones+=1
        continue
    if a[0]!=b[0]:
        bad+=1
        print("S MISMATCH",counts,edges,a,b)
        break
    maxdj=max(maxdj,abs(a[1]-b[1]))
print("trials",trials,"bad",bad,"nones",nones,"maxdj",maxdj)