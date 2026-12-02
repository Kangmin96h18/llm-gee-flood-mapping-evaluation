import math, json

TOL = 1e-12

def fsum(vals):
    s=0.0; comp=0.0
    for v in vals:
        t=s+v
        if abs(s)>=abs(v): comp += (s-t)+v
        else: comp += (v-t)+s
        s=t
    return s+comp

def prefix(values):
    out=[0.0]*(len(values)+1); s=0.0; comp=0.0
    for i,v in enumerate(values):
        t=s+v
        if abs(s)>=abs(v): comp += (s-t)+v
        else: comp += (v-t)+s
        s=t; out[i+1]=s+comp
    return out

def kittler_fast(counts, edges):
    B=len(counts)
    centers=[0.5*(edges[i]+edges[i+1]) for i in range(B)]
    total=fsum(counts)
    if not total>0: return None
    ref=fsum([c*x for c,x in zip(counts,centers)])/total
    y=[x-ref for x in centers]
    C=prefix(counts); Y1=prefix([c*v for c,v in zip(counts,y)]); Y2=prefix([c*v*v for c,v in zip(counts,y)])
    PP=prefix([1.0 if c>0 else 0.0 for c in counts])
    cand=[]
    for s in range(B-1):
        if PP[s+1]<2 or PP[B]-PP[s+1]<2: continue
        n0=C[s+1]; n1=C[B]-C[s+1]
        P0=n0/total; P1=n1/total
        m0=Y1[s+1]/n0; m1=(Y1[B]-Y1[s+1])/n1
        v0=Y2[s+1]/n0-m0*m0; v1=(Y2[B]-Y2[s+1])/n1-m1*m1
        if not v0>0 or not v1>0: continue
        J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
        cand=[cand[0]+[s], cand[1]+[J]] if cand else [[s],[J]]
    if not cand: return None
    ss=cand[0]; js=cand[1]
    jmin=min(js)
    for i in range(len(ss)):
        if js[i]<=jmin+TOL: return (ss[i],js[i],edges[ss[i]+1])
    return None

def kittler_brute(counts, edges):
    B=len(counts)
    centers=[(edges[i]+edges[i+1])/2.0 for i in range(B)]
    total=sum(counts)
    if total<=0: return None
    cand=[[],[]]
    for s in range(B-1):
        c0=counts[:s+1]; x0=centers[:s+1]; c1=counts[s+1:]; x1=centers[s+1:]
        if sum(1 for c in c0 if c>0)<2: continue
        if sum(1 for c in c1 if c>0)<2: continue
        n0=sum(c0); n1=sum(c1)
        if n0<=0 or n1<=0: continue
        P0=n0/total; P1=n1/total
        mu0=sum(c*x for c,x in zip(c0,x0))/n0
        mu1=sum(c*x for c,x in zip(c1,x1))/n1
        v0=sum(c*(x-mu0)**2 for c,x in zip(c0,x0))/n0
        v1=sum(c*(x-mu1)**2 for c,x in zip(c1,x1))/n1
        if v0<=0 or v1<=0: continue
        J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
        cand=[cand[0]+[s], cand[1]+[J]]
    if not cand[0]: return None
    ss=cand[0]; js=cand[1]; jmin=min(js)
    for i in range(len(ss)):
        if js[i]<=jmin+TOL: return (ss[i],js[i],edges[ss[i]+1])
    return None

cases = [
 ([1,2,3,4],[0,1,2,3,4]),
 ([0,0,0],[0,1,2,3]),
 ([1,1,1,1,1],[0,1,2,3,4,5]),
 ([5,5,0,0,1,1],[0,1,2,3,4,5,6]),
 ([1,0,9],[-40,-30,-20,10]),
 ([0.5,0,2.25,7.0,3.0,0,1.5],[10,10.5,11,11.5,12,12.5,13,13.5]),
 ([3,0,0,0,4],[0,2,4,6,8,10]),
 ([1,1],[0,1,2]),
 ([2,2,2,2,2,2,2],[0,1,2,3,4,5,6,7]),
 ([1e6,1e6,1,1],[1e8,1e8+1,1e8+2,1e8+3,1e8+4]),
 ([0,5,0,5,0],[0,1,2,3,4,5]),
]
out=[(c, kittler_fast(c,e), kittler_brute(c,e)) for c,e in cases]
out2=[(o[0], o[1], o[2], (o[1] is None and o[2] is None) or (o[1] is not None and o[2] is not None and o[1][0]==o[2][0] and abs(o[1][1]-o[2][1])<1e-9)) for o in out]
print(json.dumps(out2))
