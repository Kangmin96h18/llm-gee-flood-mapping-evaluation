import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def _eta_all(counts, x, mean_shift=None):
    """Return (valid_hist, function computing eta array for splits) helper."""
    pass


def _eta_splits(counts, x):
    """eta for every split s=0..B-2; nan where undefined. Returns None if histogram undefined."""
    c = np.asarray(counts, dtype=float)
    n = c.sum()
    if not (n > 0) or int((c > 0).sum()) < 2:
        return None
    mu = float((c * x).sum() / n)
    xc = x - mu
    var = float((c * xc * xc).sum() / n)
    if not (var > 0):
        return None
    c0 = np.cumsum(c)[:-1]
    s0 = np.cumsum(c * xc)[:-1]
    n1 = n - c0
    s1 = float((c * xc).sum()) - s0
    out = np.full(len(c0), np.nan)
    ok = (c0 > 0) & (n1 > 0)
    with np.errstate(all='ignore'):
        p0 = c0 / n
        p1 = n1 / n
        m0 = s0 / c0
        m1 = s1 / n1
        eta = p0 * p1 * (m0 - m1) ** 2 / var
    out[ok] = eta[ok]
    return out


def _best_split(counts, edges, lo, hi):
    edges = np.asarray(edges, dtype=float)
    x = (edges[:-1] + edges[1:]) / 2.0
    eta = _eta_splits(counts, x)
    if eta is None:
        return None
    cand = [s for s in range(len(edges) - 2) if lo <= edges[s + 1] <= hi and not math.isnan(eta[s])]
    if not cand:
        return None
    vals = [float(eta[s]) for s in cand]
    mx = max(vals)
    for s, v in zip(cand, vals):
        if v >= mx - 1e-12:
            return s, v, mx
    return None


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    tile_bmax = []
    selected = []
    pooled = np.zeros(B, dtype=float)
    for k, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            r = _best_split(t['counts'], edges, lo, hi)
            if r is not None:
                b = float(r[2])
        tile_bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(k)
            pooled += np.asarray(t['counts'], dtype=float)
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    r = _best_split(pooled, edges, lo, hi)
    if r is None:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    s, v, _ = r
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(v)}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    ts = cfg['tile_size']
    nb = cfg['histogram']['bins']
    hmin, hmax = cfg['histogram']['min'], cfg['histogram']['max']
    edges = [hmin + i * ((hmax - hmin) / nb) for i in range(nb + 1)]
    ntile = cfg['width'] // ts

    def rect(row, col):
        left, top = tr[2] + col * 10, tr[5] - row * 10
        return ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    vv = {}
    for d in ('pre', 'post'):
        v = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        vv[d] = v

    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nb, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=False)

    def tile_stat(args):
        d, idx = args
        i, j = divmod(idx, ntile)
        img = ee.Image.cat(vv[d].rename('VV'),
                           ee.Image(1).updateMask(vv[d]).rename('valid'))
        last = None
        for _ in range(3):
            try:
                r = img.reduceRegion(reducer=reducer, geometry=rect(i * ts, j * ts),
                                     crs=cfg['crs'], crsTransform=tr,
                                     maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
                                     bestEffort=False).getInfo()
                break
            except Exception as e:
                last = e
                r = None
        if r is None:
            raise last
        counts = [0.0] * nb
        raw = r.get('VV')
        if raw:
            if len(raw) != nb and False:
                raise ValueError('bad histogram')
            for left, cnt in raw:
                k = int(round((left - hmin) * nb / (hmax - hmin)))
                if not 0 <= k < nb:
                    raise ValueError('malformed histogram')
                counts[k] = float(cnt)
        valid = r.get('valid')
        valid = int(round(valid)) if valid else 0
        return counts, valid

    jobs = [(d, k) for d in ('pre', 'post') for k in range(ntile * ntile)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        stats = list(ex.map(tile_stat, jobs))

    res = {}
    water = {}
    for di, d in enumerate(('pre', 'post')):
        tiles = []
        for k in range(ntile * ntile):
            counts, valid = stats[di * ntile * ntile + k]
            tiles.append({'counts': counts, 'valid_pixels': valid, 'tile_pixels': ts * ts})
        out = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * nb
        for k in out['selected_tiles']:
            for b in range(nb):
                pooled[b] += tiles[k]['counts'][b]
        pooled = [int(round(p)) for p in pooled]
        res[d] = {'status': out['status'],
                  'tile_valid_pixels': [int(t['valid_pixels']) for t in tiles],
                  'tile_bmax': out['tile_bmax'], 'selected_tiles': out['selected_tiles'],
                  'split_index': out['split_index'], 'threshold': out['threshold'],
                  'criterion': out['criterion'], 'pooled_histogram_counts': pooled}
        if out['status'] == 'OK':
            water[d] = vv[d].lt(out['threshold']).rename('water')
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0)).rename('water')

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['pre']['status'] == 'OK' and res['post']['status'] == 'OK':
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).rename('flood'))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename('flood')

    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    ok = all(res[d]['status'] == 'OK' for d in res) and all(
        o.get('status') == 'completed' for o in outputs.values())
    result = {'status': 'OK' if ok else 'NO_BIMODAL_TILE', 'pre': res['pre'],
              'post': res['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
