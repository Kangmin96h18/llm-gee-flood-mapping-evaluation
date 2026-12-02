import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta(counts, x, s, N, mean, var):
    c0 = sum(counts[:s + 1])
    c1 = N - c0
    return c0, c1


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    x = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    cands = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    def best(counts):
        counts = [float(c) for c in counts]
        N = sum(counts)
        if N <= 0 or sum(1 for c in counts if c > 0) < 2:
            return None, None
        mean = sum(c * v for c, v in zip(counts, x)) / N
        var = sum(c * (v - mean) ** 2 for c, v in zip(counts, x)) / N
        if var <= 0:
            return None, None
        pc = [0.0]
        pm = [0.0]
        for c, v in zip(counts, x):
            pc.append(pc[-1] + c)
            pm.append(pm[-1] + c * v)
        etas = {}
        for s in cands:
            c0 = pc[s + 1]
            c1 = N - c0
            if c0 <= 0 or c1 <= 0:
                continue
            m0 = pm[s + 1] / c0
            m1 = (pm[B] - pm[s + 1]) / c1
            etas[s] = (c0 / N) * (c1 / N) * (m0 - m1) ** 2 / var
        if not etas:
            return None, None
        return max(etas.values()), etas

    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            b, _ = best(t['counts'])
        tile_bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += float(t['counts'][i])
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    m, etas = best(pooled)
    if m is None:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
                'split_index': None, 'threshold': None, 'criterion': None}
    s = min(k for k, v in etas.items() if v >= m - 1e-12)
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(etas[s])}


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    TS = cfg['tile_size']
    crs = cfg['crs']

    def rect(i, j):
        left = tr[2] + j * TS * 10
        top = tr[5] - i * TS * 10
        return ee.Geometry.Rectangle([left, top - TS * 10, left + TS * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': crs, 'crsTransform': tr,
                'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
                'bestEffort': False}

    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cnt_red = ee.Reducer.count().unweighted()
    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}
    edges = [-40 + i * (50 / 256) for i in range(257)]

    def hist_of(img, g):
        r = img.reduceRegion(reducer=hist_red, **args(g)).getInfo()
        raw = (r or {}).get('VV')
        if not raw:
            return [0] * 256
        if len(raw) != 256 or any(len(p) != 2 for p in raw):
            raise ValueError('malformed histogram')
        return [p[1] for p in raw]

    def count_of(img, g):
        r = img.reduceRegion(reducer=cnt_red, **args(g)).getInfo()
        v = (r or {}).get('VV')
        return int(v) if v else 0

    def retry(f, *a):
        for k in range(3):
            try:
                return f(*a)
            except Exception:
                if k == 2:
                    raise

    res = {}
    water = {}
    with ThreadPoolExecutor(8) as ex:
        for d in ('pre', 'post'):
            gs = [rect(i, j) for i in range(8) for j in range(8)]
            hf = [ex.submit(retry, hist_of, images[d], g) for g in gs]
            cf = [ex.submit(retry, count_of, images[d], g) for g in gs]
            hs = [f.result() for f in hf]
            cs = [f.result() for f in cf]
            payload = {'bin_edges': edges,
                       'tiles': [{'counts': h, 'valid_pixels': c, 'tile_pixels': TS * TS}
                                 for h, c in zip(hs, cs)],
                       'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']}
            out = bmax_otsu(payload)
            pooled = [0] * 256
            for k in out['selected_tiles']:
                for b in range(256):
                    pooled[b] += hs[k][b]
            pooled = [int(p) if float(p).is_integer() else p for p in pooled]
            res[d] = {'status': out['status'], 'tile_valid_pixels': cs,
                      'tile_bmax': out['tile_bmax'], 'selected_tiles': out['selected_tiles'],
                      'split_index': out['split_index'], 'threshold': out['threshold'],
                      'criterion': out['criterion'], 'pooled_histogram_counts': pooled}
            if out['status'] == 'OK':
                water[d] = images[d].lt(out['threshold'])
            else:
                water[d] = ee.Image(0).updateMask(ee.Image(0))

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = res['pre']['status'] == 'OK' and res['post']['status'] == 'OK'
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    done = all(isinstance(o, dict) and o.get('status') == 'completed' for o in outputs.values())
    result = {'status': 'OK' if both and done else 'NO_BIMODAL_TILE',
              'pre': res['pre'], 'post': res['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
