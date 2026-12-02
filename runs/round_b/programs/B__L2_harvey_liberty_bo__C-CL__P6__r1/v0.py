import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta(counts, centres, s, total, mean, var):
    n0 = sum(counts[:s + 1]); n1 = total - n0
    if n0 <= 0 or n1 <= 0:
        return None
    m0 = sum(c * x for c, x in zip(counts[:s + 1], centres[:s + 1])) / n0
    m1 = sum(c * x for c, x in zip(counts[s + 1:], centres[s + 1:])) / n1
    return (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / var


def _best(counts, centres, edges, lo, hi):
    """returns list of (s, eta) for defined candidates, or [] """
    total = float(sum(counts))
    if total <= 0 or sum(1 for c in counts if c > 0) < 2:
        return []
    mean = sum(c * x for c, x in zip(counts, centres)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / total
    if not var > 0:
        return []
    out = []
    for s in range(len(counts) - 1):
        if lo <= edges[s + 1] <= hi:
            e = _eta(counts, centres, s, total, mean, var)
            if e is not None:
                out.append((s, e))
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = float(payload['bmax_cutoff'])
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    tile_bmax, selected = [], []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        bm = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = _best([float(v) for v in t['counts']], centres, edges, lo, hi)
            if c:
                bm = max(e for _, e in c)
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += float(t['counts'][i])
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    c = _best(pooled, centres, edges, lo, hi)
    if not c:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    emax = max(e for _, e in c)
    s = min(s for s, e in c if e >= emax - 1e-12)
    eta = dict(c)[s]
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(s), 'threshold': edges[s + 1], 'criterion': eta}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    ts = cfg['tile_size']
    n = cfg['width'] // ts

    def args(i, j):
        left = tr[2] + j * ts * 10
        top = tr[5] - i * ts * 10
        g = ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                  proj=ee.Projection(cfg['crs']), geodesic=False)
        return dict(geometry=g, crs=cfg['crs'], crsTransform=tr,
                    maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'], bestEffort=False)

    h = cfg['histogram']
    nb = h['bins']
    edges = [h['min'] + i * ((h['max'] - h['min']) / nb) for i in range(nb + 1)]
    images = {d: ee.Image(cfg[d + '_id']).select('VV').toDouble().updateMask(county)
              for d in ('pre', 'post')}

    def work(d, idx):
        i, j = divmod(idx, n)
        a = args(i, j)
        img = images[d]
        hist = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(h['min'], h['max'], nb, False).unweighted(), **a).getInfo()
        cnt = img.reduceRegion(reducer=ee.Reducer.count().unweighted(), **a).getInfo()
        raw = (hist or {}).get('VV')
        if not raw:
            counts = [0.0] * nb
        else:
            if len(raw) != nb:
                raise ValueError('malformed histogram')
            counts = [float(r[1]) for r in raw]
        valid = int((cnt or {}).get('VV') or 0)
        return counts, valid

    res, water = {}, {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(8) as ex:
            out = list(ex.map(lambda k: work(d, k), range(n * n)))
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': ts * ts} for c, v in out]
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0.0] * nb
        for k in r['selected_tiles']:
            for b in range(nb):
                pooled[b] += tiles[k]['counts'][b]
        r['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        r['pooled_histogram_counts'] = [int(x) if float(x).is_integer() else x for x in pooled]
        res[d] = r
        if r['status'] == 'OK':
            water[d] = images[d].lt(r['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if all(res[d]['status'] == 'OK' for d in res):
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    keys = ['status', 'tile_valid_pixels', 'tile_bmax', 'selected_tiles', 'split_index',
            'threshold', 'criterion', 'pooled_histogram_counts']
    result = {'status': 'OK' if all(res[d]['status'] == 'OK' for d in res) else 'NO_BIMODAL_TILE',
              'pre': {k: res['pre'][k] for k in keys},
              'post': {k: res['post'][k] for k in keys},
              'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
