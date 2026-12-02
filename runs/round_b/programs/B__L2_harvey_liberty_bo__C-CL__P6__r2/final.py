import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta_all(counts, centres, edges, lo, hi):
    B = len(counts)
    T = float(sum(counts))
    if not T > 0 or sum(1 for c in counts if c > 0) < 2:
        return None
    mean = sum(c * x for c, x in zip(counts, centres)) / T
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / T
    if not var > 0:
        return None
    res = {}
    c0 = 0.0
    s0 = 0.0
    tot_s = sum(c * x for c, x in zip(counts, centres))
    for s in range(B - 1):
        c0 += counts[s]
        s0 += counts[s] * centres[s]
        e = edges[s + 1]
        if not (lo <= e <= hi):
            continue
        c1 = T - c0
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = s0 / c0
        m1 = (tot_s - s0) / c1
        res[s] = (c0 / T) * (c1 / T) * (m0 - m1) ** 2 / var
    return res


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    B = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    lo, hi = payload["threshold_range"]
    cutoff = payload["bmax_cutoff"]
    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(payload["tiles"]):
        counts = [float(c) for c in t["counts"]]
        bm = None
        if 2 * int(t["valid_pixels"]) >= int(t["tile_pixels"]):
            r = _eta_all(counts, centres, edges, lo, hi)
            if r:
                bm = max(r.values())
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += counts[i]
    out = {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax, "selected_tiles": selected,
           "split_index": None, "threshold": None, "criterion": None}
    if not selected:
        return out
    r = _eta_all(pooled, centres, edges, lo, hi)
    if not r:
        return out
    mx = max(r.values())
    s = min(k for k, v in r.items() if v >= mx - 1e-12)
    out.update(status="OK", split_index=int(s), threshold=float(edges[s + 1]), criterion=float(r[s]))
    return out


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    ts = cfg['tile_size']
    edges = [-40 + i * (50 / 256) for i in range(257)]
    hred = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cred = ee.Reducer.count().unweighted()

    def rect(row, col, size):
        left, top = tr[2] + col * 10, tr[5] - row * 10
        return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': cfg['crs'], 'crsTransform': tr,
                'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'], 'bestEffort': False}

    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}
    nt = cfg['width'] // ts

    def tile_job(arg):
        d, idx = arg
        i, j = divmod(idx, nt)
        a = args(rect(i * ts, j * ts, ts))
        for attempt in range(3):
            try:
                h = images[d].reduceRegion(reducer=hred, **a).getInfo().get('VV')
                c = images[d].reduceRegion(reducer=cred, **a).getInfo().get('VV')
                break
            except Exception:
                if attempt == 2:
                    raise
        counts = [0.0] * 256
        if h:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            for k, row in enumerate(h):
                counts[k] = float(row[1])
        return counts, int(c or 0)

    dates, water = {}, {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(8) as ex:
            rs = list(ex.map(tile_job, [(d, k) for k in range(nt * nt)]))
        tiles = [{'counts': r[0], 'valid_pixels': r[1], 'tile_pixels': ts * ts} for r in rs]
        res = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in res['selected_tiles']:
            for b in range(256):
                pooled[b] += tiles[k]['counts'][b]
        pooled = [int(x) if float(x).is_integer() else x for x in pooled]
        dates[d] = {'status': res['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                    'tile_bmax': res['tile_bmax'], 'selected_tiles': res['selected_tiles'],
                    'split_index': res['split_index'], 'threshold': res['threshold'],
                    'criterion': res['criterion'], 'pooled_histogram_counts': pooled}
        if res['status'] == 'OK':
            water[d] = images[d].lt(res['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both else 'NO_BIMODAL_TILE', 'pre': dates['pre'],
              'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
