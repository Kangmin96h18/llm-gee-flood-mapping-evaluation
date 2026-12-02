import json
from pathlib import Path


def _eta_list(counts, centers, splits):
    B = len(counts)
    total = sum(counts)
    if total <= 0 or sum(1 for c in counts if c > 0) < 2:
        return {}
    mean = sum(c * x for c, x in zip(counts, centers)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
    if var <= 0:
        return {}
    out = {}
    for s in splits:
        w0 = sum(counts[:s + 1])
        w1 = total - w0
        if w0 <= 0 or w1 <= 0:
            continue
        m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / w0
        m1 = sum(counts[i] * centers[i] for i in range(s + 1, B)) / w1
        P0 = w0 / total
        P1 = w1 / total
        out[s] = P0 * P1 * (m0 - m1) ** 2 / var
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    lo, hi = payload['threshold_range']
    cutoff = payload['bmax_cutoff']
    splits = [s for s in range(0, B - 1) if lo <= edges[s + 1] <= hi]
    tile_bmax, selected = [], []
    pooled = [0.0] * B
    for k, t in enumerate(payload['tiles']):
        counts = [float(c) for c in t['counts']]
        bm = None
        if 2 * int(t['valid_pixels']) >= int(t['tile_pixels']):
            e = _eta_list(counts, centers, splits)
            if e:
                bm = max(e.values())
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            pooled = [p + c for p, c in zip(pooled, counts)]
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    e = _eta_list(pooled, centers, splits)
    if not e:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    emax = max(e.values())
    s = min(k for k, v in e.items() if v >= emax - 1e-12)
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(e[s])}


def main():
    import ee
    import runner_io_main as rio
    inputs = rio.get_inputs()
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    county = inputs['county_mask']
    tr = cfg['window_transform']
    crs = cfg['crs']
    TS = cfg['tile_size']
    n = cfg['width'] // TS
    edges = [-40 + i * (50 / 256) for i in range(257)]

    def rect(i, j):
        left = tr[2] + TS * j * 10
        top = tr[5] - TS * i * 10
        return ee.Geometry.Rectangle([left, top - TS * 10, left + TS * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': crs, 'crsTransform': tr,
                'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
                'bestEffort': False}

    hred = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cred = ee.Reducer.count().unweighted()
    res, water = {}, {}
    images = {}
    for d in ('pre', 'post'):
        images[d] = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
    for d in ('pre', 'post'):
        img = images[d]
        items = []
        for i in range(n):
            for j in range(n):
                g = rect(i, j)
                items.append(ee.Dictionary({
                    'h': img.reduceRegion(reducer=hred, **args(g)),
                    'c': img.reduceRegion(reducer=cred, **args(g))}))
        info = ee.List(items).getInfo()
        tiles, valid = [], []
        for it in info:
            counts = [0] * 256
            raw = None
            if it.get('h'):
                vals = list(it['h'].values())
                raw = vals[0] if vals else None
            if raw:
                if len(raw) != 256:
                    raise ValueError('malformed histogram')
                for pair in raw:
                    left, cnt = pair
                    idx = int(round((left + 40) * 256 / 50))
                    if not 0 <= idx < 256:
                        raise ValueError('malformed histogram')
                    counts[idx] = cnt
            cv = 0
            if it.get('c'):
                vals = [v for v in it['c'].values() if v is not None]
                cv = int(vals[0]) if vals else 0
            valid.append(cv)
            tiles.append({'counts': counts, 'valid_pixels': cv, 'tile_pixels': TS * TS})
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                       'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0] * 256
        for k in r['selected_tiles']:
            pooled = [p + c for p, c in zip(pooled, tiles[k]['counts'])]
        r['tile_valid_pixels'] = valid
        r['pooled_histogram_counts'] = pooled
        res[d] = r
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold']).toUint8()
        else:
            water[d] = ee.Image(0).toUint8().updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = res['pre']['status'] == 'OK' and res['post']['status'] == 'OK'
    if both:
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).toUint8())
    else:
        flood = ee.Image(0).toUint8().updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    ok_exp = all(isinstance(o, dict) and o.get('status') == 'completed' for o in outputs.values())
    keys = ['status', 'tile_valid_pixels', 'tile_bmax', 'selected_tiles', 'split_index',
            'threshold', 'criterion', 'pooled_histogram_counts']
    out = {'status': 'OK' if (both and ok_exp) else 'NO_BIMODAL_TILE'}
    for d in ('pre', 'post'):
        out[d] = {k: res[d][k] for k in keys}
    out['outputs'] = outputs
    Path('result.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
