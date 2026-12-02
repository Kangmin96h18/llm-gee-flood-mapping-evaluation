import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta_all(counts, x, edges, lo, hi):
    """Return list of (s, eta) for defined candidates; None if whole undefined."""
    B = len(counts)
    N = float(sum(counts))
    pos = sum(1 for c in counts if c > 0)
    if N <= 0 or pos < 2:
        return None
    S1 = sum(c * xi for c, xi in zip(counts, x))
    S2 = sum(c * xi * xi for c, xi in zip(counts, x))
    mean = S1 / N
    var = S2 / N - mean * mean
    if var <= 0:
        return None
    out = []
    n0 = 0.0
    s0 = 0.0
    for s in range(B - 1):
        n0 += counts[s]
        s0 += counts[s] * x[s]
        e = edges[s + 1]
        if not (lo <= e <= hi):
            continue
        n1 = N - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = s0 / n0
        m1 = (S1 - s0) / n1
        P0 = n0 / N
        P1 = n1 / N
        out.append((s, P0 * P1 * (m0 - m1) ** 2 / var))
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    x = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        counts = [float(c) for c in t['counts']]
        bm = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            r = _eta_all(counts, x, edges, lo, hi)
            if r:
                bm = max(e for _, e in r)
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += counts[i]
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    r = _eta_all(pooled, x, edges, lo, hi)
    if not r:
        return res
    emax = max(e for _, e in r)
    for s, e in r:
        if e >= emax - 1e-12:
            res.update(status='OK', selected_tiles=selected, split_index=int(s),
                       threshold=float(edges[s + 1]), criterion=float(e))
            break
    return res


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    ts = cfg['tile_size']
    nt = cfg['height'] // ts
    edges = [-40 + i * (50 / 256) for i in range(257)]
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    creducer = ee.Reducer.count().unweighted()

    def rect(i, j):
        left = tr[2] + ts * j * 10
        top = tr[5] - ts * i * 10
        return ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': cfg['crs'], 'crsTransform': tr,
                'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}

    def work(arg):
        d, k = arg
        g = rect(k // nt, k % nt)
        img = images[d]
        h = img.reduceRegion(reducer=reducer, **args(g)).getInfo()
        c = img.reduceRegion(reducer=creducer, **args(g)).getInfo()
        raw = (h or {}).get('VV')
        counts = [0] * 256
        if raw:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            for i, row in enumerate(raw):
                v = row[1]
                counts[i] = int(v) if float(v).is_integer() else float(v)
        cv = (c or {}).get('VV')
        return counts, int(cv or 0)

    res = {}
    with ThreadPoolExecutor(8) as ex:
        for d in ('pre', 'post'):
            res[d] = list(ex.map(work, [(d, k) for k in range(nt * nt)]))

    dates = {}
    water = {}
    for d in ('pre', 'post'):
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': ts * ts} for c, v in res[d]]
        out = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in out['selected_tiles']:
            for i in range(256):
                pooled[i] += tiles[k]['counts'][i]
        dates[d] = {'status': out['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                    'tile_bmax': out['tile_bmax'], 'selected_tiles': out['selected_tiles'],
                    'split_index': out['split_index'], 'threshold': out['threshold'],
                    'criterion': out['criterion'], 'pooled_histogram_counts': pooled}
        if out['status'] == 'OK':
            water[d] = images[d].lt(out['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    ok = all(dates[d]['status'] == 'OK' for d in dates)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if ok:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if ok else 'NO_BIMODAL_TILE', 'pre': dates['pre'],
              'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
