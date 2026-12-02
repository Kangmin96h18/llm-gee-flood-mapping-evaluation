import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta(counts, centres, s, total, mean_t, var_t):
    n0 = 0.0; m0 = 0.0
    for k in range(s + 1):
        n0 += counts[k]; m0 += counts[k] * centres[k]
    n1 = 0.0; m1 = 0.0
    for k in range(s + 1, len(counts)):
        n1 += counts[k]; m1 += counts[k] * centres[k]
    if n0 <= 0 or n1 <= 0:
        return None
    m0 /= n0; m1 /= n1
    p0 = n0 / (n0 + n1); p1 = n1 / (n0 + n1)
    return p0 * p1 * (m0 - m1) ** 2 / var_t


def _stats(counts, centres):
    total = float(sum(counts))
    if total <= 0 or sum(1 for c in counts if c > 0) < 2:
        return None
    mean = sum(c * x for c, x in zip(counts, centres)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / total
    if var <= 0:
        return None
    return total, mean, var


def _best(counts, centres, edges, lo, hi):
    """returns list of (s, eta) defined candidates"""
    st = _stats(counts, centres)
    if st is None:
        return []
    out = []
    for s in range(len(counts) - 1):
        if lo <= edges[s + 1] <= hi:
            e = _eta(counts, centres, s, *st)
            if e is not None:
                out.append((s, e))
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    B = len(edges) - 1
    if B < 1 or any(not math.isfinite(e) for e in edges) or any(edges[i + 1] <= edges[i] for i in range(B)):
        raise ValueError('bad edges')
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    if not (0 < cutoff < 1) or lo > hi:
        raise ValueError('bad params')
    tiles = payload['tiles']
    if not tiles:
        raise ValueError('no tiles')
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    bmax = []; selected = []
    pooled = [0.0] * B
    for t, tile in enumerate(tiles):
        counts = [float(c) for c in tile['counts']]
        if len(counts) != B or any((not math.isfinite(c)) or c < 0 for c in counts):
            raise ValueError('bad counts')
        v = tile['valid_pixels']; tp = tile['tile_pixels']
        if tp <= 0 or v < 0 or v > tp:
            raise ValueError('bad pixels')
        b = None
        if 2 * v >= tp:
            cands = _best(counts, centres, edges, lo, hi)
            if cands:
                b = max(e for _, e in cands)
        bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(t)
            for k in range(B):
                pooled[k] += counts[k]
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    cands = _best(pooled, centres, edges, lo, hi)
    if not cands:
        return res
    emax = max(e for _, e in cands)
    s = min(s for s, e in cands if e >= emax - 1e-12)
    ev = dict(cands)[s]
    res.update(status='OK', selected_tiles=selected, split_index=int(s),
               threshold=float(edges[s + 1]), criterion=float(ev))
    return res


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    ts = cfg['tile_size']; nt = cfg['width'] // ts
    px = ts * tr[0]
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True)
    edges = [-40 + i * (50 / 256) for i in range(257)]

    def tile_rect(i, j):
        left = tr[2] + j * px; top = tr[5] + i * (-tr[4]) * 0 - i * px
        return ee.Geometry.Rectangle([left, top - px, left + px, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    def reduce_tile(img, tid):
        i, j = divmod(tid, nt)
        last = None
        for _ in range(4):
            try:
                d = img.reduceRegion(reducer=reducer, geometry=tile_rect(i, j), crs=cfg['crs'],
                                     crsTransform=tr, maxPixels=cfg['max_pixels'],
                                     tileScale=cfg['tile_scale'], bestEffort=False).getInfo()
                break
            except Exception as e:
                last = e; d = None
        if d is None:
            raise last
        hist = None; cnt = 0
        for k, v in d.items():
            if 'hist' in k:
                hist = v
            elif 'count' in k:
                cnt = v
        counts = [0] * 256
        if hist:
            hist = hist.get('histogram') if isinstance(hist, dict) else hist
            if len(hist) != 256:
                raise ValueError('malformed histogram')
            for k, row in enumerate(hist):
                counts[k] = row[1]
        return counts, int(round(cnt or 0))

    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}
    dates = {}; water = {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(8) as ex:
            rs = list(ex.map(lambda t: reduce_tile(images[d], t), range(nt * nt)))
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': ts * ts} for c, v in rs]
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for t in r['selected_tiles']:
            for k in range(256):
                pooled[k] += tiles[t]['counts'][k]
        pooled = [int(x) if float(x).is_integer() else x for x in pooled]
        dates[d] = {'status': r['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                    'tile_bmax': r['tile_bmax'], 'selected_tiles': r['selected_tiles'],
                    'split_index': r['split_index'], 'threshold': r['threshold'],
                    'criterion': r['criterion'], 'pooled_histogram_counts': pooled}
        if r['status'] == 'OK':
            water[d] = images[d].lt(r['threshold'])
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
