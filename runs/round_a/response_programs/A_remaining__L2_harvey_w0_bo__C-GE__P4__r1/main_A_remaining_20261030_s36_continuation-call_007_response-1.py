import ee

crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
tile_size = 512
n_rows = height // tile_size
n_cols = width // tile_size

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)
post_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").updateMask(county)

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

proj = ee.Projection(crs)
a, b, c, d, e, f = wt

def make_geom(i, j):
    r0 = i * tile_size
    r1 = (i + 1) * tile_size
    c0 = j * tile_size
    c1 = (j + 1) * tile_size
    x0 = c + c0 * a
    x1 = c + c1 * a
    y0 = f + r0 * e
    y1 = f + r1 * e
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    return ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=proj, geodesic=False)

geoms = [make_geom(i, j) for i in range(n_rows) for j in range(n_cols)]
pre_tiles = [
    pre_vv.reduceRegion(
        reducer=reducer, geometry=g, crs=crs, crsTransform=wt,
        maxPixels=100000000, tileScale=4, bestEffort=False
    ) for g in geoms
]
post_tiles = [
    post_vv.reduceRegion(
        reducer=reducer, geometry=g, crs=crs, crsTransform=wt,
        maxPixels=100000000, tileScale=4, bestEffort=False
    ) for g in geoms
]

pre_flat = [item for k in range(0, 64, 4) for item in ee.List(pre_tiles[k:k+4]).getInfo()]
post_flat = [item for k in range(0, 64, 4) for item in ee.List(post_tiles[k:k+4]).getInfo()]

edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]

def parse_tiles(flat):
    res = []
    for item in flat:
        vp = int(item["VV_count"]) if item.get("VV_count") is not None else 0
        h = item.get("VV_histogram")
        if h is None or len(h) == 0:
            counts = [0] * 256
        else:
            counts = [int(round(row[1])) for row in h]
        res = res + [{"counts": counts, "valid_pixels": vp, "tile_pixels": 262144}]
    return res

def compute_etas(counts, edges, lo, hi):
    B = len(counts)
    total = float(sum(counts))
    pos_bins = sum(1 for c in counts if c > 0)
    if total <= 0.0 or pos_bins < 2:
        return {}
    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
    m_t = sum(counts[i] * centres[i] for i in range(B)) / total
    sigma_t_sq = sum(counts[i] * ((centres[i] - m_t) ** 2) for i in range(B)) / total
    if sigma_t_sq <= 0.0:
        return {}
    etas = {}
    for s in range(B - 1):
        thr = edges[s + 1]
        if lo <= thr <= hi:
            w0 = float(sum(counts[:s + 1]))
            w1 = float(sum(counts[s + 1:]))
            if w0 > 0.0 and w1 > 0.0:
                p0 = w0 / total
                p1 = w1 / total
                m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / w0
                m1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / w1
                etas[s] = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq
    return etas

def bmax_otsu(payload):
    edges = [float(x) for x in payload["bin_edges"]]
    B = len(edges) - 1
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = float(payload["threshold_range"][0]), float(payload["threshold_range"][1])
    tile_bmax = []
    selected = []
    for idx, t in enumerate(tiles):
        vp = int(t["valid_pixels"])
        tp = int(t["tile_pixels"])
        counts = [float(c) for c in t["counts"]]
        if 2 * vp < tp:
            tile_bmax = tile_bmax + [None]
        else:
            etas = compute_etas(counts, edges, lo, hi)
            if not etas:
                tile_bmax = tile_bmax + [None]
            else:
                bm = float(max(etas.values()))
                tile_bmax = tile_bmax + [bm]
                if bm > cutoff:
                    selected = selected + [int(idx)]
    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    pooled = [sum(float(tiles[i]["counts"][b]) for i in selected) for b in range(B)]
    etas = compute_etas(pooled, edges, lo, hi)
    max_eta = max(etas.values())
    best_s = min(s for s, val in etas.items() if val >= max_eta - 1e-12)
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(etas[best_s]),
    }

pre_res = bmax_otsu({"bin_edges": edges, "tiles": parse_tiles(pre_flat), "bmax_cutoff": 0.65, "threshold_range": [-30, -5]})
post_res = bmax_otsu({"bin_edges": edges, "tiles": parse_tiles(post_flat), "bmax_cutoff": 0.65, "threshold_range": [-30, -5]})
print("PRE:", pre_res["status"], pre_res["selected_tiles"], pre_res["split_index"], pre_res["threshold"], pre_res["criterion"])
print("POST:", post_res["status"], post_res["selected_tiles"], post_res["split_index"], post_res["threshold"], post_res["criterion"])
