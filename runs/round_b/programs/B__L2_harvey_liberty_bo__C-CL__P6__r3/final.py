import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta(counts, centers, s):
    n = len(counts)
    c0 = sum(counts[:s + 1])
    c1 = sum(counts[s + 1:])
    if not (c0 > 0 and c1 > 0):
        return None
    tot = c0 + c1
    mean = sum(c * x for c, x in zip(counts, centers)) / tot
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / tot
    m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / c0
    m1 = sum(counts[i] * centers[i] for i in range(s + 1, n)) / c1
    return (c0 / tot) * (c1 / tot) * (m0 - m1) ** 2 / var


def _best(counts, edges, lo, hi):
    """returns (list of (s, eta)) of defined candidates"""
    B = len(counts)
    total = sum(counts)
    if not total > 0 or sum(1 for c in counts if c > 0) < 2:
        return []
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    out = []
    for s in range(0, B - 1):
        if lo <= edges[s + 1] <= hi:
            e = _eta(counts, centers, s)
            if e is not None:
                out.append((s, e))
    return out


def bmax_otsu(payload):
    edges = [float(x) for x in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    tile_bmax = []
    selected = []
    for k, t in enumerate(tiles):
        counts = [float(c) for c in t['counts']]
        bm = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            cands = _best(counts, edges, lo, hi)
            if cands:
                bm = max(e for _, e in cands)
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    pooled = [0.0] * B
    for k in selected:
        for i, c in enumerate(tiles[k]['counts']):
            pooled[i] += float(c)
    cands = _best(pooled, edges, lo, hi)
    res['selected_tiles'] = selected
    if not cands:
        return res
    emax = max(e for _, e in cands)
    for s, e in cands:
        if e >= emax - 1e-12:
            res['status'] = 'OK'
            res['split_index'] = int(s)
            res['threshold'] = float(edges[s + 1])
            res['criterion'] = float(e)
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
    edges = [-40 + i * (50 / 256) for i in range(257)]
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True)

    def rect(i, j):
        left = tr[2] + j * ts * 10
        top = tr[5] - i * ts * 10
        return ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    def reduce_tile(img, k):
        i, j = divmod(k, 8)
        d = img.reduceRegion(reducer=reducer, geometry=rect(i, j), crs=cfg['crs'],
                             crsTransform=tr, maxPixels=100000000, tileScale=4,
                             bestEffort=False).getInfo() or {}
        hist = None
        cnt = 0
        for v in d.values():
            if isinstance(v, list):
                hist = v
            elif v is not None:
                cnt = v
        counts = [0.0] * 256
        if hist:
            if len(hist) != 256:
                raise ValueError('malformed histogram')
            for n, pair in enumerate(hist):
                counts[n] = float(pair[1])
        return counts, int(round(cnt))

    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}
    info = {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(8) as ex:
            rs = list(ex.map(lambda k: reduce_tile(images[d], k), range(64)))
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': ts * ts} for c, v in rs]
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in r['selected_tiles']:
            for n in range(256):
                pooled[n] += tiles[k]['counts'][n]
        pooled = [int(p) if float(p).is_integer() else p for p in pooled]
        info[d] = {'status': r['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                   'tile_bmax': r['tile_bmax'], 'selected_tiles': r['selected_tiles'],
                   'split_index': r['split_index'], 'threshold': r['threshold'],
                   'criterion': r['criterion'], 'pooled_histogram_counts': pooled}

    def masked():
        return ee.Image(0).updateMask(ee.Image(0)).rename('VV')

    water = {}
    for d in ('pre', 'post'):
        if info[d]['status'] == 'OK':
            water[d] = images[d].lt(info[d]['threshold'])
        else:
            water[d] = masked()
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = info['pre']['status'] == 'OK' and info['post']['status'] == 'OK'
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = masked()
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both else 'NO_BIMODAL_TILE',
              'pre': info['pre'], 'post': info['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
