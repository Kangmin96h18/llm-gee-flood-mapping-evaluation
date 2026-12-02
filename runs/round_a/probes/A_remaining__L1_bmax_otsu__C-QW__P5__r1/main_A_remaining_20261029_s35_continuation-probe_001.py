
edges = [float(v) for v in range(9)]
c = [0.0,5.0,5.0,0.0,0.0,5.0,5.0,0.0]
x = [0.5*(edges[i]+edges[i+1]) for i in range(8)]
tot = sum(c)
mu = sum(ci*xi for ci,xi in zip(c,x))/tot
s2 = sum(ci*(xi-mu)**2 for ci,xi in zip(c,x))/tot
etas = []
for s in range(7):
    w0 = sum(c[:s+1]); w1 = sum(c[s+1:])
    if w0 <= 0 or w1 <= 0:
        continue
    m0 = sum(ci*xi for ci,xi in zip(c[:s+1],x[:s+1]))/w0
    m1 = sum(ci*xi for ci,xi in zip(c[s+1:],x[s+1:]))/w1
    etas = etas + [(s, (w0/tot)*(w1/tot)*(m0-m1)**2/s2)]
print("mu", mu, "sigma2", s2)
print(etas)
mx = max(e[1] for e in etas)
print("max", mx, "smallest s within 1e-12", min(e[0] for e in etas if e[1] >= mx - 1e-12))

u = [0.0,1.0,3.0,8.0,20.0,8.0,3.0,1.0]
tot2 = sum(u)
mu2 = sum(ci*xi for ci,xi in zip(u,x))/tot2
s22 = sum(ci*(xi-mu2)**2 for ci,xi in zip(u,x))/tot2
ue = []
for s in range(7):
    w0 = sum(u[:s+1]); w1 = sum(u[s+1:])
    if w0 <= 0 or w1 <= 0:
        continue
    m0 = sum(ci*xi for ci,xi in zip(u[:s+1],x[:s+1]))/w0
    m1 = sum(ci*xi for ci,xi in zip(u[s+1:],x[s+1:]))/w1
    ue = ue + [(s, (w0/tot2)*(w1/tot2)*(m0-m1)**2/s22)]
print("unimodal etas", ue)
print("unimodal Bmax", max(e[1] for e in ue))
