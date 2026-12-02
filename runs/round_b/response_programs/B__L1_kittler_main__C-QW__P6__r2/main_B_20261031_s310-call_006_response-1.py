
import math

def inc(edges, counts):
    B = len(counts)
    if B < 2: return None
    centers = [(edges[i]+edges[i+1])*0.5 for i in range(B)]
    total = sum(counts)
    if total <= 0: return None
    W0_arr=[0.0]*B; M2_arr=[0.0]*B; pos_arr=[0]*B
    W0=0.0; m0=0.0; M2_0=0.0; pos0=0
    for s in range(B-1):
        w=float(counts[s]); x=centers[s]
        if w>0: pos0+=1
        Wn=W0+w
        if w>0:
            if W0>0:
                d=x-m0; m0+=d*w/Wn; M2_0+=w*d*(x-m0)
            else:
                m0=x
        W0=Wn; W0_arr[s]=W0; M2_arr[s]=M2_0; pos_arr[s]=pos0
    cands=[]
    W1=0.0; m1=0.0; M2_1=0.0; pos1=0
    for s in range(B-2,-1,-1):
        w=float(counts[s+1]); x=centers[s+1]
        if w>0: pos1+=1
        Wn=W1+w
        if w>0:
            if W1>0:
                d=x-m1; m1+=d*w/Wn; M2_1+=w*d*(x-m1)
            else:
                m1=x
        W1=Wn
        if pos_arr[s]>=2 and pos1>=2:
            Wa=W0_arr[s]; v0=M2_arr[s]/Wa; v1=M2_1/W1
            if v0>0 and v1>0:
                P0=Wa/total; P1=W1/total
                J=1+2*(P0*0.5*math.log(v0)+P1*0.5*math.log(v1))-2*(P0*math.log(P0)+P1*math.log(P1))
                if J==J and abs(J)<1e308: cands=cands+[(s,J)]
    if not cands: return None
    cands=sorted(cands)
    Jmin=min(sj[1] for sj in cands)
    for sj in cands:
        if sj[1]<=Jmin+1e-12: return sj
    return None

def brute(edges, counts):
    B=len(counts)
    centers=[(edges[i]+edges[i+1])/2 for i in range(B)]
    total=sum(counts)
    if total<=0: return None
    cands=[]
    for s in range(B-1):
        ok=True; st=[]
        for idx in (list(range(0,s+1)), list(range(s+1,B))):
            pos=sum(1 for i in idx if counts[i]>0)
            W=sum(counts[i] for i in idx)
            if pos<2 or W<=0: ok=False; break
            m=sum(counts[i]*centers[i] for i in idx)/W
            v=sum(counts[i]*(centers[i]-m)**2 for i in idx)/W
            if v<=0: ok=False; break
            st=st+[(W/total,v)]
        if not ok: continue
        (P0,v0),(P1,v1)=st
        J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
        cands=cands+[(s,J)]
    if not cands: return None
    Jmin=min(sj[1] for sj in cands)
    for sj in cands:
        if sj[1]<=Jmin+1e-12: return sj
    return None

print("mid zeros:", inc([0,1,2,3,4,5],[0,5,5,0,0]), brute([0,1,2,3,4,5],[0,5,5,0,0]))
print("two spikes:", inc([0,1,2,3,4,5],[0,5,0,5,0]), brute([0,1,2,3,4,5],[0,5,0,5,0]))
print("sparse ok:", inc([0,1,2,3,4,5,6],[1,0,2,0,3,4]), brute([0,1,2,3,4,5,6],[1,0,2,0,3,4]))
print("frac:", inc([-2.5,0.0,1.5,3.0,9.0],[0.25,1.5,2.75,0.5]), brute([-2.5,0.0,1.5,3.0,9.0],[0.25,1.5,2.75,0.5]))
print("b1:", inc([0,1],[3]), brute([0,1],[3]))

state=[12345]
def rnd():
    state[0]=(state[0]*6364136223846793005+1442695040888963407)%(2**64)
    return state[0]/2**64

maxdiff=0.0; mism=0; nok=0
for t in range(1500):
    B=2+int(rnd()*11)
    e0=rnd()*200-100
    edges=[e0]
    for i in range(B): edges=edges+[edges[-1]+1e-3+rnd()*20]
    kind=rnd()
    if kind<0.35:
        picks=[0,0,0,1,2,5.5,10]
        counts=[picks[int(rnd()*7)] for k in range(B)]
    elif kind<0.7:
        counts=[rnd()*1000 for k in range(B)]
    else:
        counts=[rnd()*1e6 for k in range(B)]
    a=inc(edges,counts); b=brute(edges,counts)
    if a is not None: nok+=1
    if (a is None)!=(b is None):
        mism+=1; print("MISM none",edges,counts,a,b); break
    if a is not None:
        if a[0]!=b[0]:
            mism+=1; print("MISM s",edges,counts,a,b); break
        maxdiff=max(maxdiff,abs(a[1]-b[1]))
print("mismatches:",mism,"valid cases:",nok,"max J diff:",maxdiff)
