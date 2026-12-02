import ee
import math

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").updateMask(county)

comb_img = pre.rename("pre").addBands(post.rename("post"))
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
proj = ee.Projection(crs)
a, b, c, d, e, f = transform

rects = [
    comb_img.reduceRegion(
        reducer=reducer,
        geometry=ee.Geometry.Rectangle(
            [
                min(c + a * (512 * j), c + a * (512 * (j + 1))),
                min(f + e * (512 * i), f + e * (512 * (i + 1))),
                max(c + a * (512 * j), c + a * (512 * (j + 1))),
                max(f + e * (512 * i), f + e * (512 * (i + 1))),
            ],
            proj=proj,
            geodesic=False,
        ),
        crs=crs,
        crsTransform=transform,
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False,
    )
    for i in range(8)
    for j in range(8)
]

batches = [ee.List(rects[k:k+8]).getInfo() for k in range(0, 64, 8)]
flat = [item for b in batches for item in b]

bin_edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
centers = [(bin_edges[i] + bin_edges[i+1]) / 2.0 for i in range(256)]
cand_s = [s for s in range(255) if -30.0 <= bin_edges[s+1] <= -5.0]

def compute_etas(counts):
    pos_bins = sum(1 for c in counts if c > 0)
    total = sum(counts)
    if total <= 0 or pos_bins < 2:
        return None
    mean_t = sum(c * x for c, x in zip(counts, centers)) / total
    var_t = sum(c * ((x - mean_t) ** 2) for c, x in zip(counts, centers)) / total
    res = {}
    for s in cand_s:
        n0 = sum(counts[:s+1])
        n1 = sum(counts[s+1:])
        if n0 > 0 and n1 > 0:
            p0 = n0 / total
            p1 = n1 / total
            m0 = sum(counts[i] * centers[i] for i in range(s+1)) / n0
            m1 = sum(counts[i] * centers[i] for i in range(s+1, 256)) / n1
            res[s] = p0 * p1 * ((m0 - m1) ** 2) / var_t
    return res if res else None

for prefix in ["pre", "post"]:
    selected = []
    for idx, item in enumerate(flat):
        vp = int(item[prefix + "_count"] or 0)
        h = item[prefix + "_histogram"]
        counts = [0] * 256 if h is None else [int(round(r[1])) for r in h]
        if 2 * vp >= 262144:
            etas = compute_etas(counts)
            bmax = max(etas.values()) if etas else None
            if bmax is not None and bmax > 0.65:
                selected.append((idx, bmax, counts))
    print(prefix, "selected indices:", [x[0] for x in selected])
    pooled = [sum(x[2][b] for x in selected) for b in range(256)]
    p_etas = compute_etas(pooled)
    max_eta = max(p_etas.values())
    best_s = min(s for s in cand_s if s in p_etas and p_etas[s] >= max_eta - 1e-12)
    print(prefix, "best_s:", best_s, "thr:", bin_edges[best_s+1], "crit:", p_etas[best_s])
