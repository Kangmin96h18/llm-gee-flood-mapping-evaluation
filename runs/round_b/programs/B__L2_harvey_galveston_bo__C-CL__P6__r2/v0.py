import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def _eta_all(counts, x, lo_idx):
    pass


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = float(payload['bmax_cutoff'])
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    x = np.array([(edges[i] + edges[i + 1]) / 2.0 for i in range(B)], dtype=np.float64)
    cands = [s for s in range(0, B - 1) if lo <= edges[s + 1] <= hi]

    def best(counts):
        c = np.asarray(counts, dtype=np.float64)
        T = c.sum()
        if not T > 0 or int((c > 0).sum()) < 2:
            return None, None
        mu = (c * x).sum() / T
        var = (c * (x - mu) ** 2).sum() / T
        if not var > 0:
            return None, None
        cc = np.cumsum(c)
        cx = np.cumsum(c * x)
        etas = {}
        for s in cands:
            c0 = cc[s]
            c1 = T - c0
            if not (c0 > 0 and c1 > 0):
                continue
            m0 = cx[s] / c0
            m1 = (cx[-1] - cx[s]) / c1
            etas[s] = (c0 / T) * (c1 / T) * (m0 - m1) ** 2 / var
        if not etas:
            return None, None
        mx = max(etas.values())
        for s in cands:
            if s in etas and etas[s] >= mx - 1e-12:
                return s, etas[s], mx
        return None, None

    def bm(counts):
        r = best(counts)
        if r[0] is None:
            return None
        return float(r[2])

    tile_bmax = []
    selected = []
    pooled = np.zeros(B, dtype=np.float64)
    for k, t in enumerate(tiles):
        v = None
        if 2 * int(t['valid_pixels']) >= int(t['tile_pixels']):
            v = bm(t['counts'])
        tile_bmax.append(v)
        if v is not None and v > cutoff:
            selected.append(k)
            pooled += np.asarray(t['counts'], dtype=np.float64)
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return res
    r = best(pooled)
    if r[0] is None:
        return res
    s = int(r[0])
    res.update(status='OK', selected_tiles=selected, split_index=s,
               threshold=float(edges[s + 1]), criterion=float(r[1]))
    return res


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    TS = cfg['tile_size']
    n = cfg['width'] // TS

    def rargs(geom):
        return {'geometry': geom, 'crs': cfg['crs'], 'crsTransform': tr,
                'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
                'bestEffort': False}

    def rect(i, j):
        left = tr[2] + j * TS * 10
        top = tr[5] - i * TS * 10
        return ee.Geometry.Rectangle([left, top - TS * 10, left + TS * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cnt_red = ee.Reducer.count().unweighted()
    edges = [-40 + i * (50 / 256) for i in range(257)]

    def parse(raw):
        counts = [0.0] * 256
        if not raw:
            return counts
        if len(raw) != 256:
            raise ValueError('malformed histogram')
        for left, c in raw:
            counts[int(round((left + 40) * 256 / 50))] = c
        return counts

    vv = {}
    for d in ('pre', 'post'):
        vv[d] = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)

    def tile_job(args):
        d, i, j = args
        g = rect(i, j)
        for attempt in range(3):
            try:
                h = vv[d].reduceRegion(reducer=hist_red, **rargs(g)).getInfo()
                c = vv[d].reduceRegion(reducer=cnt_red, **rargs(g)).getInfo()
                return h.get('VV') if h else None, c.get('VV') if c else None
            except Exception:
                if attempt == 2:
                    raise

    out = {}
    water = {}
    for d in ('pre', 'post'):
        jobs = [(d, i, j) for i in range(n) for j in range(n)]
        with ThreadPoolExecutor(8) as ex:
            rs = list(ex.map(tile_job, jobs))
        tiles = []
        for raw, cnt in rs:
            tiles.append({'counts': parse(raw), 'valid_pixels': int(cnt or 0),
                          'tile_pixels': TS * TS})
        res = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                         'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in res['selected_tiles']:
            pooled = [a + b for a, b in zip(pooled, tiles[k]['counts'])]
        pooled = [int(round(v)) if float(v).is_integer() else float(v) for v in pooled]
        out[d] = {'status': res['status'],
                  'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                  'tile_bmax': res['tile_bmax'], 'selected_tiles': res['selected_tiles'],
                  'split_index': res['split_index'], 'threshold': res['threshold'],
                  'criterion': res['criterion'], 'pooled_histogram_counts': pooled}
        if res['status'] == 'OK':
            water[d] = vv[d].lt(res['threshold']).rename('water')
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0)).rename('water')
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both_ok = out['pre']['status'] == 'OK' and out['post']['status'] == 'OK'
    if both_ok:
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).rename('flood'))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename('flood')
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'status': 'OK' if both_ok and all(o.get('status') == 'completed' for o in outputs.values()) else 'NO_BIMODAL_TILE',
              'pre': out['pre'], 'post': out['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', result['status'])


if __name__ == '__main__':
    main()
