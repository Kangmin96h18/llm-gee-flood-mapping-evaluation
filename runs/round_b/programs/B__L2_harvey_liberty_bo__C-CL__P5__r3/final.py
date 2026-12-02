import json
import time
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    x = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    cands = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    def eta_all(counts):
        T = sum(counts)
        if T == 0 or sum(1 for c in counts if c > 0) < 2:
            return {}
        mu = sum(c * xi for c, xi in zip(counts, x)) / T
        var = sum(c * (xi - mu) ** 2 for c, xi in zip(counts, x)) / T
        if var <= 0:
            return {}
        out = {}
        for s in cands:
            n0 = sum(counts[:s + 1])
            n1 = T - n0
            if n0 <= 0 or n1 <= 0:
                continue
            m0 = sum(counts[i] * x[i] for i in range(s + 1)) / n0
            m1 = sum(counts[i] * x[i] for i in range(s + 1, B)) / n1
            out[s] = (n0 / T) * (n1 / T) * (m0 - m1) ** 2 / var
        return out

    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            e = eta_all(t['counts'])
            if e:
                b = max(e.values())
        tile_bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += t['counts'][i]
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    e = eta_all(pooled)
    if not e:
        return res
    m = max(e.values())
    s = min(k for k, v in e.items() if v >= m - 1e-12)
    res.update(status='OK', split_index=int(s), threshold=float(edges[s + 1]), criterion=float(e[s]))
    return res


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    TS = cfg['tile_size']
    crs = cfg['crs']
    edges = [-40 + i * (50 / 256) for i in range(257)]
    hist = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()

    def rect(i, j):
        left = tr[2] + TS * j * 10
        top = tr[5] - TS * i * 10
        return ee.Geometry.Rectangle([left, top - TS * 10, left + TS * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': crs, 'crsTransform': tr, 'maxPixels': 100000000,
                'tileScale': cfg['tile_scale'], 'bestEffort': False}

    def fetch(objs):
        try:
            return ee.List(objs).getInfo()
        except ee.EEException as e:
            if len(objs) == 1:
                time.sleep(3)
                return ee.List(objs).getInfo()
            m = len(objs) // 2
            time.sleep(2)
            return fetch(objs[:m]) + fetch(objs[m:])

    vv = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}
    info = {}
    water = {}
    masked = ee.Image(0).updateMask(ee.Image(0)).rename('VV')
    for d in ('pre', 'post'):
        img = vv[d]
        objs = []
        for i in range(8):
            for j in range(8):
                g = rect(i, j)
                objs.append(ee.Dictionary({
                    'h': img.reduceRegion(reducer=hist, **args(g)),
                    'c': img.reduceRegion(reducer=ee.Reducer.count(), **args(g))}))
        R = []
        for k in range(0, 64, 4):
            R += fetch(objs[k:k + 4])
        tiles, valid = [], []
        for r in R:
            counts = [0.0] * 256
            raw = (r.get('h') or {}).get('VV')
            if raw:
                if len(raw) != 256:
                    raise ValueError('malformed histogram')
                for k, pair in enumerate(raw):
                    counts[k] = float(pair[1])
            v = int((r.get('c') or {}).get('VV') or 0)
            valid.append(v)
            tiles.append({'counts': counts, 'valid_pixels': v, 'tile_pixels': TS * TS})
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in r['selected_tiles']:
            for b in range(256):
                pooled[b] += tiles[k]['counts'][b]
        pooled = [int(p) if float(p).is_integer() else p for p in pooled]
        info[d] = {'status': r['status'], 'tile_valid_pixels': valid, 'tile_bmax': r['tile_bmax'],
                   'selected_tiles': r['selected_tiles'], 'split_index': r['split_index'],
                   'threshold': r['threshold'], 'criterion': r['criterion'],
                   'pooled_histogram_counts': pooled}
        water[d] = img.lt(r['threshold']).rename('VV') if r['status'] == 'OK' else masked
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = info['pre']['status'] == 'OK' and info['post']['status'] == 'OK'
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known).rename('VV')
    else:
        flood = masked
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both else 'NO_BIMODAL_TILE', 'pre': info['pre'],
              'post': info['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
