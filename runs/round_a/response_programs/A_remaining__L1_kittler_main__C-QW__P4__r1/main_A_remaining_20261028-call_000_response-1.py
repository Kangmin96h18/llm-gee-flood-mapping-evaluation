import math
edges=[0,1,2,3,4]; counts=[1,2,3,4]
B=len(counts)
centers=[(edges[i]+edges[i+1])/2 for i in range(B)]
total=sum(counts)
cands=[]
for s in range(B-1):
    stats=[]; ok=True
    for lo,hi in ((0,s),(s+1,B-1)):
        seg=counts[lo:hi+1]; segx=centers[lo:hi+1]
        csum=sum(seg); pos=sum(1 for c in seg if c>0)
        if csum<=0 or pos<2:
            ok=False; break
        mean=sum(c*x for c,x in zip(seg,segx))/csum
        var=sum(c*(x-mean)**2 for c,x in zip(seg,segx))/csum
        if var<=0:
            ok=False; break
        stats.append((csum,var))
    if not ok:
        continue
    (c0,v0),(c1,v1)=stats
    P0=c0/total; P1=c1/total
    J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
    cands.append((s,J))
print(cands)
print("total>0:", total>0)
