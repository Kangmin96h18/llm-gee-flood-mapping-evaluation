import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta_list(counts, centers, cand):
    B = len(counts)
    T = float(sum(counts))
    npos = sum(1 for c in counts if c > 0)
    if T <= 0 or npos < 2:
        return None
    mean = sum(c * x for c, x in zip(counts, centers)) / T
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / T
    if var <= 0:
        return None
    res = {}
    for s in cand:
        n0 = float(sum(counts[:s + 1]))
        n1 = T - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / n0
        m1 = sum(counts[i] * centers[i] for i in range(s + 1, B)) / n1
        p0, p1 = n0 / T, n1 / T
        res[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return res


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']
    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    tile_bmax, selected = [], []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        bm = None
        if 2 * int(t['valid_pixels']) >= int(t['tile_pixels']):
            etas = _eta_list(t['counts'], centers, cand)
            if etas:
                bm = float(max(etas.values()))
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += t['counts'][i]
    out = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if not selected:
        return out
    etas = _eta_list(pooled, centers, cand)
    if not etas:
        return out
    emax = max(etas.values())
    s = min(k for k, v in etas.items() if v >= emax - 1e-12)
    out.update(status='OK', selected_tiles=selected, split_index=int(s),
               threshold=float(edges[s + 1]), criterion=float(etas[s]))
    return out


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    TS = cfg['tile_size']
    n = cfg['width'] // TS
    edges = [-40 + i * 50 / 256 for i in range(257)]
    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cnt_red = ee.Reducer.count().unweighted()

    def args(geom):
        return {'geometry': geom, 'crs': cfg['crs'], 'crsTransform': tr,
                'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
                'bestEffort': False}

    def rect(i, j):
        left = tr[2] + j * TS * 10
        top = tr[5] - i * TS * 10
        return ee.Geometry.Rectangle([left, top - TS * 10, left + TS * 10, top],
                                     proj=ee.Projection(cfg['crs']), geodesic=False)

    def parse_hist(raw):
        counts = [0.0] * 256
        if not raw:
            return counts
        if len(raw) == 256:
            return [float(r[1]) for r in raw]
        for left, c in raw:
            idx = int(round((left + 40) * 256 / 50))
            if not 0 <= idx < 256:
                raise ValueError('bad histogram')
            counts[idx] = float(c)
        return counts

    imgs = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}

    def work(d, i, j):
        g = rect(i, j)
        for attempt in range(4):
            try:
                h = imgs[d].reduceRegion(reducer=hist_red, **args(g)).getInfo()
                c = imgs[d].reduceRegion(reducer=cnt_red, **args(g)).getInfo()
                return parse_hist((h or {}).get('VV')), int((c or {}).get('VV') or 0)
            except Exception:
                if attempt == 3:
                    raise
    res = {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(8) as ex:
            futs = [ex.submit(work, d, i, j) for i in range(n) for j in range(n)]
            res[d] = [f.result() for f in futs]

    dates, water = {}, {}
    for d in ('pre', 'post'):
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': TS * TS} for c, v in res[d]]
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in r['selected_tiles']:
            for b in range(256):
                pooled[b] += tiles[k]['counts'][b]
        pooled = [int(x) if float(x).is_integer() else x for x in pooled]
        dates[d] = {'status': r['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                    'tile_bmax': r['tile_bmax'], 'selected_tiles': r['selected_tiles'],
                    'split_index': r['split_index'], 'threshold': r['threshold'],
                    'criterion': r['criterion'], 'pooled_histogram_counts': pooled}
        if r['status'] == 'OK':
            water[d] = imgs[d].lt(r['threshold'])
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
    done = all(o.get('status') == 'completed' for o in outputs.values())
    result = {'status': 'OK' if both and done else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', result['status'])


if __name__ == '__main__':
    main()
