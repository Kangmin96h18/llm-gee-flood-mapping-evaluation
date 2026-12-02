import math
edges=[0,1,2,3,4]; counts=[1,2,3,4]
centers=[(edges[i]+edges[i+1])/2 for i in range(4)]
T=sum(counts)
out=[]
for s in range(3):
    c0=counts[:s+1]; c1=counts[s+1:]
    x0=centers[:s+1]; x1=centers[s+1:]
    n0=sum(1 for c in c0 if c>0); n1=sum(1 for c in c1 if c>0)
    if n0<2 or n1<2:
        print(s, "invalid", n0, n1)
    else:
        P0=sum(c0)/T; P1=sum(c1)/T
        m0=sum(c*x for c,x in zip(c0,x0))/sum(c0)
        m1=sum(c*x for c,x in zip(c1,x1))/sum(c1)
        v0=sum(c*(x-m0)**2 for c,x in zip(c0,x0))/sum(c0)
        v1=sum(c*(x-m1)**2 for c,x in zip(c1,x1))/sum(c1)
        J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
        print(s, edges[s+1], v0, v1, J)
