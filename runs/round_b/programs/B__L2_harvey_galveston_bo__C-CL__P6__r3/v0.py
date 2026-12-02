import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta_all(counts, centres, cand):
    total = float(sum(counts))
    if total <= 0 or sum(1 for c in counts if c > 0) < 2:
        return {}
    mean = sum(c * x for c, x in zip(counts, centres)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / total
    if var <= 0:
        return {}
    out = {}
    n0 = 0.0
    s0 = 0.0
    B = len(counts)
    cs = set(cand)
    for s in range(B - 1):
        n0 += counts[s]
        s0 += counts[s] * centres[s]
        if s not in cs:
            continue
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = s0 / n0
        m1 = (mean * total - s0) / n1
        out[s] = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / var
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            e = _eta_all(t['counts'], centres, cand)
            if e:
                b = max(e.values())
        tile_bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += t['counts'][i]
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    e = _eta_all(pooled, centres, cand)
    if not e:
        res['selected_tiles'] = selected
        return res
    m = max(e.values())
    s = min(k for k, v in e.items() if v >= m - 1e-12)
    res.update(status='OK', selected_tiles=selected, split_index=int(s),
               threshold=float(edges[s + 1]), criterion=float(e[s]))
    return res


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    TS = cfg['tile_size']
    nb = cfg['histogram']['bins']
    hmin, hmax = cfg['histogram']['min'], cfg['histogram']['max']
    edges = [hmin + i * (hmax - hmin) / nb for i in range(nb + 1)]

    def region(row, col, size):
        left, top = tr[2] + col * 10, tr[5] - row * 10
        return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nb, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True)
    images = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}

    def one(args):
        d, i, j = args
        r = images[d].reduceRegion(reducer=reducer, geometry=region(i * TS, j * TS, TS),
                                   crs=cfg['crs'], crsTransform=tr,
                                   maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
                                   bestEffort=False).getInfo() or {}
        h = None
        cnt = 0
        for k, v in r.items():
            if k.endswith('histogram'):
                h = v
            elif k.endswith('count'):
                cnt = v
        counts = [0] * nb
        if h:
            if len(h) != nb:
                raise ValueError('malformed histogram')
            for idx, p in enumerate(h):
                counts[idx] = int(round(p[1])) if float(p[1]).is_integer() else p[1]
        return counts, int(cnt or 0)

    results = {}
    for d in ('pre', 'post'):
        jobs = [(d, i, j) for i in range(8) for j in range(8)]
        with ThreadPoolExecutor(8) as ex:
            out = list(ex.map(one, jobs))
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': TS * TS} for c, v in out]
        res = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * nb
        for k in res['selected_tiles']:
            for b in range(nb):
                pooled[b] += tiles[k]['counts'][b]
        res['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        res['pooled_histogram_counts'] = pooled
        results[d] = res

    empty = ee.Image(0).updateMask(ee.Image(0))
    water = {}
    for d in ('pre', 'post'):
        if results[d]['status'] == 'OK':
            water[d] = images[d].lt(results[d]['threshold'])
        else:
            water[d] = empty
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if results['pre']['status'] == 'OK' and results['post']['status'] == 'OK':
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = empty
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    allok = all(results[d]['status'] == 'OK' for d in results)
    keys = ['status', 'tile_valid_pixels', 'tile_bmax', 'selected_tiles', 'split_index',
            'threshold', 'criterion', 'pooled_histogram_counts']
    result = {'status': 'OK' if allok else 'NO_BIMODAL_TILE',
              'pre': {k: results['pre'][k] for k in keys},
              'post': {k: results['post'][k] for k in keys},
              'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', result['status'])


if __name__ == '__main__':
    main()
