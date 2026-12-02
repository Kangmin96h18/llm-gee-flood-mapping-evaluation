import ee, json

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)

def tile_rect(i, j):
    row = 512 * i
    col = 512 * j
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + 512 * tr[0]
    bottom = top + 512 * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(crs), geodesic=False)

hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
count_reducer = ee.Reducer.count().unweighted()
combined = hist_reducer.combine(count_reducer, sharedInputs=True)

def fetch_tiles(img):
    res = []
    for i in range(8):
        row_res = ee.List([
            img.reduceRegion(
                reducer=combined,
                geometry=tile_rect(i, j),
                crs=crs,
                crsTransform=tr,
                maxPixels=100000000,
                tileScale=4,
                bestEffort=False
            )
            for j in range(8)
        ]).getInfo()
        res = res + row_res
    tiles = []
    for d in res:
        raw = d.get("VV_histogram")
        counts = [0] * 256
        for left, cnt in (raw or []):
            idx = int(round((left + 40.0) * 256.0 / 50.0))
            counts[idx] = int(round(cnt))
        vp = int(round(d.get("VV_count") or 0))
        tiles = tiles + [{"counts": counts, "valid_pixels": vp, "tile_pixels": 262144}]
    return tiles

def compute_etas(counts, edges, lo, hi):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return {}
    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    mean_total = sum(counts[i] * centres[i] for i in range(B)) / total
    var_total = sum(counts[i] * ((centres[i] - mean_total) ** 2) for i in range(B)) / total
    if var_total <= 0.0:
        return {}
    etas = {}
    c0 = 0.0
    sum0 = 0.0
    sum_all = sum(counts[i] * centres[i] for i in range(B))
    for s in range(B - 1):
        c0 += counts[s]
        sum0 += counts[s] * centres[s]
        c1 = total - c0
        thresh = edges[s + 1]
        if lo <= thresh <= hi and c0 > 0.0 and c1 > 0.0:
            p0 = c0 / total
            p1 = c1 / total
            m0 = sum0 / c0
            m1 = (sum_all - sum0) / c1
            etas[s] = float(p0 * p1 * ((m0 - m1) ** 2) / var_total)
    return etas

edges = [-40.0 + i * 50.0 / 256.0 for i in range(257)]
for name, img in [("pre", pre), ("post", post)]:
    tiles = fetch_tiles(img)
    tile_bmax = []
    selected = []
    for idx, t in enumerate(tiles):
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            etas = compute_etas(t["counts"], edges, -30.0, -5.0)
            bm = max(etas.values()) if etas else None
        else:
            bm = None
        tile_bmax = tile_bmax + [bm]
        if bm is not None and bm > 0.65:
            selected = selected + [idx]
    print(name, "selected:", selected)
    if selected:
        pooled = [sum(tiles[idx]["counts"][b] for idx in selected) for b in range(256)]
        petas = compute_etas(pooled, edges, -30.0, -5.0)
        eta_max = max(petas.values())
        best_s = min(s for s, val in petas.items() if val >= eta_max - 1e-12)
        print(name, "split:", best_s, "thresh:", edges[best_s + 1], "crit:", petas[best_s])
