
import math
edges=[0,1,2,3,4]; counts=[1,2,3,4]
centers=[edges[i]+(edges[i+1]-edges[i])/2 for i in range(4)]
print(centers)
B=4
# quick sanity of J at s=1
import statistics
W0=3.0; m0=(1*0.5+2*1.5)/3; v0=(1*(0.5-m0)**2+2*(1.5-m0)**2)/3
W1=7.0; m1=(3*2.5+4*3.5)/7; v1=(3*(2.5-m1)**2+4*(3.5-m1)**2)/7
P0=0.3;P1=0.7
J=1+(P0*math.log(v0)+P1*math.log(v1))-2*(P0*math.log(P0)+P1*math.log(P1))
print(J)
