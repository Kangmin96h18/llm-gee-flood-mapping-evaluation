import math
edges=(0,1,2,3,4); counts=(1,2,3,4)
B=4
centers=tuple((edges[i]+edges[i+1])/2 for i in range(B))
total=10.0
out=""
for s in range(B-1):
    ok=True
    vals=()
    for lo,hi in ((0,s),(s+1,B-1)):
        csum=sum(counts[lo:hi+1])
        pos=sum(1 for c in counts[lo:hi+1] if c>0)
        if csum<=0 or pos<2:
            ok=False
        else:
            mean=sum(counts[i]*centers[i] for i in range(lo,hi+1))/csum
            var=sum(counts[i]*(centers[i]-mean)**2 for i in range(lo,hi+1))/csum
            if var<=0:
                ok=False
            else:
                vals=vals+((csum,var),)
    if ok and len(vals)==2:
        (c0,v0),(c1,v1)=vals
        P0=c0/total; P1=c1/total
        J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
        out=out+"s="+str(s)+" J="+str(J)+"\n"
print(out if out else "NO_VALID_SPLIT")
print(centers)
