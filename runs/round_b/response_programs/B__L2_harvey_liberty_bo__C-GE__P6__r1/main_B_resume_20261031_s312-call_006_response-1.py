import ee
import math

crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").updateMask(county)

def region(row, col, size=512):
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(crs), geodesic=False)

both = ee.Image.cat(pre.rename("pre"), post.rename("post"))
comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
info = [
    ee.List([
        both.reduceRegion(
            reducer=comb,
            geometry=region(i * 512, j * 512, 512),
            crs=crs,
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
        for j in range(8)
    ]).getInfo()
    for i in range(8)
]

def parse_hist(raw):
    if raw is None:
        return [0] * 256
    counts = [0] * 256
    for left, count in raw:
        idx = int(round((left + 40.0) * 256.0 / 50.0))
        counts[idx] = int(round(count))
    return counts

def compute_etas(counts, edges, lo, hi):
    B = len(counts)
    total = float(sum(counts))
    pos_bins = sum(1 for c in counts if c > 0)
    if total <= 0.0 or pos_bins < 2:
        return None
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    mean_t = sum(counts[i] * centres[i] for i in range(B)) / total
    var_t = sum(counts[i] * ((centres[i] - mean_t) ** 2) for i in range(B)) / total
    if var_t <= 0.0:
        return None
    c0 = 0.0
    sum0 = 0.0
    sum_t = sum(counts[i] * centres[i] for i in range(B))
    etas = {}
    for s in range(B - 1):
        c0 += float(counts[s])
        sum0 += float(counts[s]) * centres[s]
        edge_s1 = edges[s + 1]
        if lo <= edge_s1 <= hi:
            c1 = total - c0
            if c0 > 0.0 and c1 > 0.0:
                p0 = c0 / total
                p1 = c1 / total
                m0 = sum0 / c0
                m1 = (sum_t - sum0) / c1
                etas[s] = (p0 * p1 * ((m0 - m1) ** 2)) / var_t
    return etas

edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
for d in ("pre", "post"):
    tiles = []
    for i in range(8):
        for j in range(8):
            cell = info[i][j]
            vp = int(cell.get(d + "_count") or 0)
            cts = parse_hist(cell.get(d + "_histogram"))
            tiles = tiles + [{"counts": cts, "valid_pixels": vp, "tile_pixels": 262144}]
    selected = []
    bmax_list = []
    for idx, t in enumerate(tiles):
        if 2 * t["valid_pixels"] < t["tile_pixels"]:
            bmax_list = bmax_list + [None]
        else:
            etas = compute_etas(t["counts"], edges, -30.0, -5.0)
            if not etas:
                bmax_list = bmax_list + [None]
            else:
                bm = max(etas.values())
                bmax_list = bmax_list + [bm]
                if bm > 0.65:
                    selected = selected + [idx]
    print(d, "selected:", selected)
    if selected:
        pooled = [sum(tiles[idx]["counts"][b] for idx in selected) for b in range(256)]
        etas = compute_etas(pooled, edges, -30.0, -5.0)
        eta_max = max(etas.values())
        best_s = min(s for s, v in etas.items() if v >= eta_max - 1e-12)
        print(d, "split:", best_s, "thr:", edges[best_s + 1], "crit:", etas[best_s])
