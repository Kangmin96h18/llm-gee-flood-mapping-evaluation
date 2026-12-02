import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta(counts, centres, s):
    pass


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    x = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    def best(counts):
        # returns (max eta, smallest s within 1e-12) or None
        c = [float(v) for v in counts]
        tot = sum(c)
        if tot <= 0 or sum(1 for v in c if v > 0) < 2:
            return None
        mean = sum(ci * xi for ci, xi in zip(c, x)) / tot
        var = sum(ci * (xi - mean) ** 2 for ci, xi in zip(c, x)) / tot
        if var <= 0:
            return None
        n0 = 0.0
        s0 = 0.0
        pre = []
        for i in range(B):
            n0 += c[i]
            s0 += c[i] * x[i]
            pre.append((n0, s0))
        sall = pre[-1][1]
        etas = {}
        for s in cand:
            n0, s0 = pre[s]
            n1 = tot - n0
            if n0 <= 0 or n1 <= 0:
                continue
            m0 = s0 / n0
            m1 = (sall - s0) / n1
            etas[s] = (n0 / tot) * (n1 / tot) * (m0 - m1) ** 2 / var
        if not etas:
            return None
        mx = max(etas.values())
        for s in cand:
            if s in etas and etas[s] >= mx - 1e-12:
                return mx, s, etas[s]
        return None

    tile_bmax, selected = [], []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            r = best(t['counts'])
            if r is not None:
                b = float(r[0])
        tile_bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += float(t['counts'][i])
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    r = best(pooled)
    if r is None:
        return res
    res.update(status='OK', selected_tiles=selected, split_index=int(r[1]),
               threshold=float(edges[r[1] + 1]), criterion=float(r[2]))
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
    proj = ee.Projection(cfg['crs'])

    def rect(i, j):
        left = tr[2] + ts * j * 10
        top = tr[5] - ts * i * 10
        return ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                     proj=proj, geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': cfg['crs'], 'crsTransform': tr,
                'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}

    def parse_hist(raw):
        counts = [0.0] * 256
        if not raw:
            return counts
        if len(raw) != 256:
            raise ValueError('malformed histogram')
        for left, c in raw:
            idx = int(round((left + 40) * 256 / 50))
            counts[idx] = float(c)
        return counts

    def work(arg):
        d, k = arg
        g = rect(k // nt, k % nt)
        h = images[d].reduceRegion(reducer=hist_red, **args(g)).get('VV')
        c = images[d].reduceRegion(reducer=ee.Reducer.count().unweighted(), **args(g)).get('VV')
        out = ee.Dictionary({'h': h, 'c': c}).getInfo()
        return parse_hist(out.get('h')), int(out.get('c') or 0)

    dates, water = {}, {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(8) as ex:
            rs = list(ex.map(work, [(d, k) for k in range(nt * nt)]))
        tiles = [{'counts': h, 'valid_pixels': v, 'tile_pixels': ts * ts} for h, v in rs]
        res = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in res['selected_tiles']:
            for i in range(256):
                pooled[i] += tiles[k]['counts'][i]
        pooled = [int(round(v)) for v in pooled]
        dates[d] = {'status': res['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                    'tile_bmax': res['tile_bmax'], 'selected_tiles': res['selected_tiles'],
                    'split_index': res['split_index'], 'threshold': res['threshold'],
                    'criterion': res['criterion'], 'pooled_histogram_counts': pooled}
        if res['status'] == 'OK':
            water[d] = images[d].lt(res['threshold'])
        else:
            water[d] = images[d].multiply(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = images['pre'].multiply(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both else 'NO_BIMODAL_TILE', 'pre': dates['pre'],
              'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
