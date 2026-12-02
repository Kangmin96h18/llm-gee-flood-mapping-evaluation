import ee

crs = "EPSG:5070"
window_transform = [10, 0, 49850, 0, -10, 788420]
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)

def tile_rect(i, j):
    left = window_transform[2] + j * 512 * 10
    top = window_transform[5] - i * 512 * 10
    return ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)

r_hist = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
r_cnt = ee.Reducer.count().unweighted()

edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(256)]
cand_s = [s for s in range(255) if -30.0 <= edges[s + 1] <= -5.0]

def compute_etas(counts):
    pos = sum(1 for c in counts if c > 0)
    tot = float(sum(counts))
    if tot <= 0 or pos < 2:
        return {}
    mt = sum(counts[i] * centres[i] for i in range(256)) / tot
    vt = sum(counts[i] * ((centres[i] - mt) ** 2) for i in range(256)) / tot
    res = {}
    for s in cand_s:
        w0 = float(sum(counts[:s + 1]))
        w1 = float(sum(counts[s + 1:]))
        if w0 <= 0 or w1 <= 0:
            continue
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / w0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, 256)) / w1
        res[s] = (w0 / tot) * (w1 / tot) * ((m0 - m1) ** 2) / vt
    return res

for name, img in [("pre", pre), ("post", post)]:
    tiles = []
    for i in range(8):
        for j0 in (0, 4):
            batch = ee.List([
                ee.List([
                    img.reduceRegion(reducer=r_hist, geometry=tile_rect(i, j), crs=crs, crsTransform=window_transform, maxPixels=100000000, tileScale=4, bestEffort=False),
                    img.reduceRegion(reducer=r_cnt, geometry=tile_rect(i, j), crs=crs, crsTransform=window_transform, maxPixels=100000000, tileScale=4, bestEffort=False)
                ])
                for j in range(j0, j0 + 4)
            ]).getInfo()
            for pair in batch:
                raw = pair[0].get("VV") or []
                cnt = int(pair[1].get("VV") or 0)
                c_arr = [0] * 256
                for left, c in raw:
                    c_arr[int(round((left + 40.0) * 256.0 / 50.0))] = int(round(c))
                tiles = tiles + [{"counts": c_arr, "valid_pixels": cnt, "tile_pixels": 262144}]
    bmaxs = []
    sel = []
    for idx, t in enumerate(tiles):
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            es = compute_etas(t["counts"])
            bm = max(es.values()) if es else None
        else:
            bm = None
        bmaxs = bmaxs + [bm]
        if bm is not None and bm > 0.65:
            sel = sel + [idx]
    pooled = [sum(tiles[idx]["counts"][b] for idx in sel) for b in range(256)]
    pes = compute_etas(pooled)
    emax = max(pes.values())
    best_s = min(s for s in cand_s if s in pes and pes[s] >= emax - 1e-12)
    print(name, "selected:", sel, "split:", best_s, "thr:", edges[best_s + 1], "crit:", pes[best_s])
