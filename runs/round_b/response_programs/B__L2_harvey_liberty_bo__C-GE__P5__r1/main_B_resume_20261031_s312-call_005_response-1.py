import ee

task = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 95930, 0, -10, 829380],
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m",
  "county_asset_band": "b1",
}

raw_county = ee.Image(task['county_asset_id']).select(task['county_asset_band'])
county = raw_county.updateMask(raw_county.eq(1)).rename('county')

tr = task['window_transform']
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

def parse_hist(raw):
    counts = [0] * 256
    if raw is None:
        return counts
    for entry in raw:
        idx = int(round((entry[0] + 40.0) * 256.0 / 50.0))
        counts[idx] = int(entry[1])
    return counts

def get_tiles(img_id):
    img = ee.Image(img_id).select('VV').toDouble().updateMask(county)
    def tile_red(i, j):
        row = 512 * i
        col = 512 * j
        left = tr[2] + col * tr[0]
        top = tr[5] + row * tr[4]
        right = left + 512 * tr[0]
        bottom = top + 512 * tr[4]
        geom = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(task['crs']), geodesic=False)
        return img.reduceRegion(
            reducer=reducer,
            geometry=geom,
            crs=task['crs'],
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
    rows = [ee.List([tile_red(i, j) for j in range(8)]).getInfo() for i in range(8)]
    return [{
        'counts': parse_hist(cell.get('VV_histogram')),
        'valid_pixels': int(cell.get('VV_count') or 0),
        'tile_pixels': 262144
    } for r in rows for cell in r]

def bmax_otsu(payload):
    edges = [float(x) for x in payload['bin_edges']]
    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    lo, hi = float(payload['threshold_range'][0]), float(payload['threshold_range'][1])
    cutoff = float(payload['bmax_cutoff'])
    cand_s = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    def calc_etas(counts):
        pos_bins = sum(1 for c in counts if c > 0)
        total = float(sum(counts))
        if total <= 0 or pos_bins < 2:
            return {}
        m_t = sum(counts[i] * centers[i] for i in range(B)) / total
        sig_t2 = sum(counts[i] * ((centers[i] - m_t) ** 2) for i in range(B)) / total
        out = {}
        for s in cand_s:
            w0 = float(sum(counts[:s + 1]))
            w1 = float(sum(counts[s + 1:]))
            if w0 <= 0 or w1 <= 0:
                continue
            p0 = w0 / total
            p1 = w1 / total
            m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / w0
            m1 = sum(counts[i] * centers[i] for i in range(s + 1, B)) / w1
            out[s] = (p0 * p1 * ((m0 - m1) ** 2)) / sig_t2
        return out

    tile_bmax = []
    selected_tiles = []
    for idx, t in enumerate(payload['tiles']):
        vp = int(t['valid_pixels'])
        tp = int(t['tile_pixels'])
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue
        etas = calc_etas(t['counts'])
        if not etas:
            tile_bmax.append(None)
            continue
        bm = float(max(etas.values()))
        tile_bmax.append(bm)
        if bm > cutoff:
            selected_tiles.append(int(idx))

    if not selected_tiles:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    pooled = [0.0] * B
    for idx in selected_tiles:
        c = payload['tiles'][idx]['counts']
        pooled = [pooled[i] + float(c[i]) for i in range(B)]
    etas = calc_etas(pooled)
    eta_max = max(etas.values())
    best_s = min(s for s, val in etas.items() if val >= eta_max - 1e-12)
    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(best_s),
        'threshold': float(edges[best_s + 1]),
        'criterion': float(etas[best_s]),
    }

edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
for name, img_id in [('pre', task['pre_id']), ('post', task['post_id'])]:
    tiles = get_tiles(img_id)
    res = bmax_otsu({
        'bin_edges': edges,
        'tiles': tiles,
        'bmax_cutoff': 0.65,
        'threshold_range': [-30, -5]
    })
    print(name, res['status'], "selected:", res['selected_tiles'], "split:", res['split_index'], "thr:", res['threshold'], "crit:", res['criterion'])
