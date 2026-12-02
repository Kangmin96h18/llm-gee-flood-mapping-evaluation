import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta(counts, centres, s, total, var_total, mean_total):
    c0 = sum(counts[:s + 1])
    c1 = sum(counts[s + 1:])
    if c0 <= 0 or c1 <= 0:
        return None
    m0 = sum(c * x for c, x in zip(counts[:s + 1], centres[:s + 1])) / c0
    m1 = sum(c * x for c, x in zip(counts[s + 1:], centres[s + 1:])) / c1
    p0 = c0 / total
    p1 = c1 / total
    return p0 * p1 * (m0 - m1) ** 2 / var_total


def _best(counts, edges, lo, hi):
    """Return (list of (s, eta)) of defined candidates, or None if whole undefined."""
    B = len(counts)
    total = float(sum(counts))
    if total <= 0 or sum(1 for c in counts if c > 0) < 2:
        return []
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    mean = sum(c * x for c, x in zip(counts, centres)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / total
    if var <= 0:
        return []
    out = []
    for s in range(0, B - 1):
        if lo <= edges[s + 1] <= hi:
            e = _eta(counts, centres, s, total, var, mean)
            if e is not None:
                out.append((s, e))
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        counts = [float(c) for c in t['counts']]
        bm = None
        if 2 * int(t['valid_pixels']) >= int(t['tile_pixels']):
            cands = _best(counts, edges, lo, hi)
            if cands:
                bm = max(e for _, e in cands)
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += counts[i]
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    cands = _best(pooled, edges, lo, hi)
    if not cands:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    emax = max(e for _, e in cands)
    s = min(s for s, e in cands if e >= emax - 1e-12)
    eta = dict(cands)[s]
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(eta)}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    crs = cfg['crs']
    TS = cfg['tile_size']
    nt = cfg['height'] // TS
    left0, top0 = tr[2], tr[5]
    edges = [-40 + i * (50 / 256) for i in range(257)]
    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cnt_red = ee.Reducer.count().unweighted()

    def rect(i, j):
        l = left0 + j * TS * 10
        t = top0 - i * TS * 10
        return ee.Geometry.Rectangle([l, t - TS * 10, l + TS * 10, t],
                                     proj=ee.Projection(crs), geodesic=False)

    def run(img, reducer, geom):
        return img.reduceRegion(reducer=reducer, geometry=geom, crs=crs, crsTransform=tr,
                                maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
                                bestEffort=False).getInfo()

    images = {d: ee.Image(cfg[d + '_id']).select('VV').toDouble().updateMask(county)
              for d in ('pre', 'post')}

    def tile_job(args):
        d, k = args
        i, j = divmod(k, nt)
        g = rect(i, j)
        h = run(images[d], hist_red, g)
        c = run(images[d], cnt_red, g)
        counts = [0] * 256
        raw = (h or {}).get('VV')
        if raw:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            for idx, (left, cnt) in enumerate(raw):
                counts[idx] = cnt
        v = (c or {}).get('VV')
        return counts, int(v or 0)

    res = {}
    with ThreadPoolExecutor(8) as ex:
        for d in ('pre', 'post'):
            res[d] = list(ex.map(tile_job, [(d, k) for k in range(nt * nt)]))

    dates = {}
    water = {}
    empty = ee.Image(0).updateMask(ee.Image(0))
    for d in ('pre', 'post'):
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': TS * TS} for c, v in res[d]]
        out = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in out['selected_tiles']:
            for b in range(256):
                pooled[b] += tiles[k]['counts'][b]
        dates[d] = {'status': out['status'], 'tile_valid_pixels': [int(t['valid_pixels']) for t in tiles],
                    'tile_bmax': out['tile_bmax'], 'selected_tiles': out['selected_tiles'],
                    'split_index': out['split_index'], 'threshold': out['threshold'],
                    'criterion': out['criterion'], 'pooled_histogram_counts': pooled}
        if out['status'] == 'OK':
            water[d] = images[d].lt(out['threshold'])
        else:
            water[d] = empty
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = empty
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both else 'NO_BIMODAL_TILE', 'pre': dates['pre'],
              'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
