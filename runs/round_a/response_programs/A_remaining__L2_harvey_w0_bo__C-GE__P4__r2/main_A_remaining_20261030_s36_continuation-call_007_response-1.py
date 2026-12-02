import ee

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
    res = {
        s: (sum(counts[:s+1]) / total) * (sum(counts[s+1:]) / total) * (
            (sum(counts[i] * centers[i] for i in range(s+1)) / sum(counts[:s+1])) -
            (sum(counts[i] * centers[i] for i in range(s+1, 256)) / sum(counts[s+1:]))
        ) ** 2 / var_t
        for s in cand_s
        if sum(counts[:s+1]) > 0 and sum(counts[s+1:]) > 0
    }
    return res if res else None

for prefix in ["pre", "post"]:
    tiles_data = [
        (
            idx,
            int(item[prefix + "_count"] or 0),
            [0] * 256 if item[prefix + "_histogram"] is None else [int(round(r[1])) for r in item[prefix + "_histogram"]],
        )
        for idx, item in enumerate(flat)
    ]
    bmaxs = [
        (max(etas.values()) if etas else None) if 2 * vp >= 262144 else None
        for (idx, vp, counts), etas in ((td, compute_etas(td[2])) for td in tiles_data)
    ]
    sel = [idx for idx, bm in enumerate(bmaxs) if bm is not None and bm > 0.65]
    print(prefix, "selected:", sel)
    pooled = [sum(tiles_data[idx][2][b] for idx in sel) for b in range(256)]
    p_etas = compute_etas(pooled)
    max_eta = max(p_etas.values())
    best_s = min(s for s in cand_s if s in p_etas and p_etas[s] >= max_eta - 1e-12)
    print(prefix, "best_s:", best_s, "thr:", bin_edges[best_s+1], "crit:", p_etas[best_s])
