import ee

crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)
post_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble().updateMask(county)

comb = ee.Image.cat([pre_img.rename("pre"), post_img.rename("post")])
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    reducer2=ee.Reducer.count().unweighted(), sharedInputs=True
)

res_all = {}
for i in range(8):
    dicts = {}
    for j in range(8):
        tid = 8 * i + j
        row = 512 * i
        col = 512 * j
        left = tr[2] + col * 10
        top = tr[5] - row * 10
        geom = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
        dicts[str(tid)] = comb.reduceRegion(
            reducer=reducer,
            geometry=geom,
            crs=crs,
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
    batch = ee.Dictionary(dicts).getInfo()
    for k in batch:
        res_all[k] = batch[k]

def compute_etas(counts, edges, lo, hi):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0)
    total = float(sum(counts))
    if total <= 0 or pos_bins < 2:
        return {}
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    mean_total = sum(counts[i] * centers[i] for i in range(B)) / total
    var_total = sum(counts[i] * (centers[i] - mean_total) ** 2 for i in range(B)) / total
    if var_total <= 0:
        return {}
    etas = {}
    c0 = 0.0
    sum0 = 0.0
    for s in range(B - 1):
        c0 += counts[s]
        sum0 += counts[s] * centers[s]
        c1 = total - c0
        thr = edges[s + 1]
        if lo <= thr <= hi:
            if c0 > 0 and c1 > 0:
                p0 = c0 / total
                p1 = c1 / total
                m0 = sum0 / c0
                m1 = (total * mean_total - sum0) / c1
                etas[s] = float(p0 * p1 * (m0 - m1) ** 2 / var_total)
    return etas

def bmax_otsu(payload):
    edges = [float(x) for x in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = float(payload["threshold_range"][0]), float(payload["threshold_range"][1])
    B = len(edges) - 1
    tile_bmax = []
    selected_tiles = []
    for idx, t in enumerate(tiles):
        vp = int(t["valid_pixels"])
        tp = int(t["tile_pixels"])
        counts = [float(c) for c in t["counts"]]
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue
        etas = compute_etas(counts, edges, lo, hi)
        if not etas:
            tile_bmax.append(None)
            continue
        bm = max(etas.values())
        tile_bmax.append(float(bm))
        if bm > cutoff:
            selected_tiles.append(int(idx))
    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    pooled = [0.0] * B
    for idx in selected_tiles:
        tc = tiles[idx]["counts"]
        for b in range(B):
            pooled[b] += float(tc[b])
    etas = compute_etas(pooled, edges, lo, hi)
    if not etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    eta_max = max(etas.values())
    best_s = min(s for s, val in etas.items() if val >= eta_max - 1e-12)
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(etas[best_s]),
    }

edges = [-40 + i * (50 / 256) for i in range(257)]
for date in ("pre", "post"):
    tiles = []
    for tid in range(64):
        d = res_all[str(tid)]
        raw_h = d.get(date + "_histogram")
        counts = [0] * 256
        for left, count in raw_h or []:
            counts[int(round((left + 40) * 256 / 50))] = int(count)
        vp = int(d.get(date + "_count") or 0)
        tiles.append({"counts": counts, "valid_pixels": vp, "tile_pixels": 262144})
    out = bmax_otsu({"bin_edges": edges, "tiles": tiles, "bmax_cutoff": 0.65, "threshold_range": [-30, -5]})
    print(date, "status:", out["status"], "selected:", out["selected_tiles"], "split:", out["split_index"], "thr:", out["threshold"], "crit:", out["criterion"])
