import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import math


def _eta(counts, centers, s):
    n = len(counts)
    c0 = sum(counts[:s + 1]); c1 = sum(counts[s + 1:])
    if c0 <= 0 or c1 <= 0:
        return None
    tot = c0 + c1
    m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / c0
    m1 = sum(counts[i] * centers[i] for i in range(s + 1, n)) / c1
    mean = (c0 * m0 + c1 * m1) / tot
    var = sum(counts[i] * (centers[i] - mean) ** 2 for i in range(n)) / tot
    if var <= 0:
        return None
    return (c0 / tot) * (c1 / tot) * (m0 - m1) ** 2 / var


def _best(counts, edges, lo, hi):
    B = len(counts)
    if sum(counts) <= 0 or sum(1 for c in counts if c > 0) < 2:
        return None, None
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    vals = []
    for s in range(0, B - 1):
        if lo <= edges[s + 1] <= hi:
            e = _eta(counts, centers, s)
            if e is not None:
                vals.append((s, e))
    if not vals:
        return None, None
    mx = max(e for _, e in vals)
    for s, e in vals:
        if e >= mx - 1e-12:
            return s, e, mx
    return None, None


def bmax_otsu(payload):
    edges = [float(x) for x in payload['bin_edges']]
    lo, hi = payload['threshold_range']
    cutoff = payload['bmax_cutoff']
    B = len(edges) - 1
    tile_bmax, selected = [], []
    pooled = [0] * B
    for k, t in enumerate(payload['tiles']):
        counts = t['counts']
        bm = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            r = _best(counts, edges, lo, hi)
            if r[0] is not None:
                bm = float(r[2])
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            pooled = [pooled[i] + counts[i] for i in range(B)]
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    r = _best(pooled, edges, lo, hi)
    if r[0] is None:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    s, e = r[0], r[1]
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(e)}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    ts = cfg['tile_size']
    nt = cfg['width'] // ts
    proj = ee.Projection(cfg['crs'])

    def rect(i, j):
        left = tr[2] + ts * j * tr[0]
        top = tr[5] + ts * i * tr[4]
        return ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                     proj=proj, geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': cfg['crs'], 'crsTransform': tr,
                'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cnt_red = ee.Reducer.count().unweighted()
    edges = [-40 + i * 50 / 256 for i in range(257)]
    imgs = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}

    def one(task):
        d, k = task
        i, j = divmod(k, nt)
        g = rect(i, j)
        h = imgs[d].reduceRegion(reducer=hist_red, **args(g)).getInfo()
        c = imgs[d].reduceRegion(reducer=cnt_red, **args(g)).getInfo()
        raw = (h or {}).get('VV')
        counts = [0] * 256
        if raw:
            if len(raw) != 256 and not all(len(p) == 2 for p in raw):
                raise ValueError('malformed histogram')
            for p in raw:
                idx = int(round((p[0] + 40) * 256 / 50))
                if not (0 <= idx < 256):
                    raise ValueError('malformed histogram')
                counts[idx] = p[1]
        v = (c or {}).get('VV')
        return counts, int(v or 0)

    res = {}
    with ThreadPoolExecutor(8) as ex:
        for d in ('pre', 'post'):
            res[d] = list(ex.map(one, [(d, k) for k in range(nt * nt)]))

    out, water = {}, {}
    empty = ee.Image(0).updateMask(ee.Image(0))
    for d in ('pre', 'post'):
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': ts * ts} for c, v in res[d]]
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in r['selected_tiles']:
            pooled = [pooled[b] + tiles[k]['counts'][b] for b in range(256)]
        out[d] = {'status': r['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                  'tile_bmax': r['tile_bmax'], 'selected_tiles': r['selected_tiles'],
                  'split_index': r['split_index'], 'threshold': r['threshold'],
                  'criterion': r['criterion'], 'pooled_histogram_counts': pooled}
        water[d] = imgs[d].lt(r['threshold']) if r['status'] == 'OK' else empty

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = out['pre']['status'] == 'OK' and out['post']['status'] == 'OK'
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = empty
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both else 'NO_BIMODAL_TILE', 'pre': out['pre'],
              'post': out['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
