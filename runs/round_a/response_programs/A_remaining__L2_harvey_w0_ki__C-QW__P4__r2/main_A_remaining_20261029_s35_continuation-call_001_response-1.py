
import ee, json, math
crs = "EPSG:5070"
transform = [10,0,49850,0,-10,788420]
width = height = 4096
xmin = transform[2]; ymax = transform[5]
xmax = xmin + transform[0]*width; ymin = ymax + transform[4]*height
rect = ee.Geometry.Rectangle([xmin,ymin,xmax,ymax], proj=ee.Projection(crs), geodesic=False)
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county = county_raw.updateMask(county_raw.eq(1))
vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV")
masked = vv.updateMask(vv.mask().And(county.mask()))
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = masked.reduceRegion(reducer=red, geometry=rect, crs=crs, crsTransform=transform,
                          maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print("keys:", list(res.keys()) if isinstance(res, dict) else type(res))
h = res["VV"]
print("len:", len(h))
print("first3:", h[:3])
print("last3:", h[-3:])
counts = [float(p[1]) for p in h]
print("total:", sum(counts))
edges = [-40 + i*(50.0/256) for i in range(257)]
print("edges match:", all(abs(h[i][0]-edges[i]) < 1e-9 for i in range(256)))
print("types:", type(h[0][0]), type(h[0][1]))

lo, hi = -30.0, -5.0
B = len(counts)
centers = [0.5*(edges[i]+edges[i+1]) for i in range(B)]
total = math.fsum(counts)
def J_at(s):
    sum0 = math.fsum(counts[:s+1]); sum1 = math.fsum(counts[s+1:])
    P0 = sum0/total; P1 = sum1/total
    m0 = math.fsum(counts[i]*centers[i] for i in range(s+1))/sum0
    m1 = math.fsum(counts[i]*centers[i] for i in range(s+1,B))/sum1
    v0 = math.fsum(counts[i]*(centers[i]-m0)**2 for i in range(s+1))/sum0
    v1 = math.fsum(counts[i]*(centers[i]-m1)**2 for i in range(s+1,B))/sum1
    return 1 + 2*(P0*math.log(math.sqrt(v0)) + P1*math.log(math.sqrt(v1))) - 2*(P0*math.log(P0) + P1*math.log(P1))
cands = []
for s in range(B-1):
    e = edges[s+1]
    if not (lo <= e <= hi): continue
    pos0 = sum(1 for c in counts[:s+1] if c > 0); pos1 = sum(1 for c in counts[s+1:] if c > 0)
    if pos0 < 2 or pos1 < 2: continue
    cands.append(s)
Jmin = min(J_at(s) for s in cands) if cands else None
if Jmin is None:
    print("NO_VALID_SPLIT")
else:
    sel = next(s for s in cands if J_at(s) <= Jmin + 1e-12)
    print("PRE split:", sel, "threshold:", edges[sel+1], "J:", repr(J_at(sel)), "Jmin:", repr(Jmin))
