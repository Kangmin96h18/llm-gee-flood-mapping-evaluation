import json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _eta_list(counts, centres, cand):
    B = len(counts)
    total = float(sum(counts))
    pos = sum(1 for c in counts if c > 0)
    if total <= 0 or pos < 2:
        return {}
    mean = sum(c * x for c, x in zip(counts, centres)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / total
    if not var > 0:
        return {}
    out = {}
    c0 = 0.0
    w0 = 0.0
    pre = []
    for i in range(B):
        c0 += counts[i]
        w0 += counts[i] * centres[i]
        pre.append((c0, w0))
    wt = sum(c * x for c, x in zip(counts, centres))
    for s in cand:
        n0, s0 = pre[s]
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = s0 / n0
        m1 = (wt - s0) / n1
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
            e = _eta_list(t['counts'], centres, cand)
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
    e = _eta_list(pooled, centres, cand)
    if not e:
        return res
    mx = max(e.values())
    s = min(k for k, v in e.items() if v >= mx - 1e-12)
    res.update(status='OK', selected_tiles=selected, split_index=int(s),
               threshold=edges[s + 1], criterion=e[s])
    return res


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    crs = cfg['crs']
    TS = cfg['tile_size']
    nt = cfg['height'] // TS
    hist = cfg['histogram']
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / hist['bins'] for i in range(hist['bins'] + 1)]
    nb = hist['bins']

    def rect(i, j):
        left = tr[2] + TS * j * 10
        top = tr[5] - TS * i * 10
        return ee.Geometry.Rectangle([left, top - TS * 10, left + TS * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def args(g):
        return {'geometry': g, 'crs': crs, 'crsTransform': tr,
                'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
                'bestEffort': False}

    def parse(raw):
        if not raw:
            return [0.0] * nb
        if len(raw) != nb:
            raise ValueError('malformed histogram')
        return [float(r[1]) for r in raw]

    imgs = {d: ee.Image(cfg[d + '_id']).select('VV').updateMask(county) for d in ('pre', 'post')}

    def work(d, idx):
        i, j = divmod(idx, nt)
        g = rect(i, j)
        img = imgs[d]
        for attempt in range(3):
            try:
                h = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                                     **args(g)).getInfo()
                c = img.reduceRegion(reducer=ee.Reducer.count().unweighted(), **args(g)).getInfo()
                return parse((h or {}).get('VV')), int((c or {}).get('VV') or 0)
            except ValueError:
                raise
            except Exception:
                if attempt == 2:
                    raise

    results = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for d in ('pre', 'post'):
            results[d] = list(ex.map(lambda k: work(d, k), range(nt * nt)))

    dates = {}
    for d in ('pre', 'post'):
        tiles = [{'counts': c, 'valid_pixels': v, 'tile_pixels': TS * TS} for c, v in results[d]]
        r = bmax_otsu({'bin_edges': edges, 'tiles': tiles, 'bmax_cutoff': cfg['bmax_cutoff'],
                       'threshold_range': cfg['threshold_range']})
        pooled = [0.0] * nb
        for k in r['selected_tiles']:
            for b in range(nb):
                pooled[b] += tiles[k]['counts'][b]
        dates[d] = {'status': r['status'], 'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                    'tile_bmax': r['tile_bmax'], 'selected_tiles': r['selected_tiles'],
                    'split_index': r['split_index'], 'threshold': r['threshold'],
                    'criterion': r['criterion'],
                    'pooled_histogram_counts': [int(x) if float(x).is_integer() else x for x in pooled]}

    masked = ee.Image(0).updateMask(ee.Image(0))
    water = {}
    for d in ('pre', 'post'):
        if dates[d]['status'] == 'OK':
            water[d] = imgs[d].lt(dates[d]['threshold'])
        else:
            water[d] = masked
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if all(dates[d]['status'] == 'OK' for d in dates):
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = masked
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    ok = all(dates[d]['status'] == 'OK' for d in dates) and all(
        isinstance(o, dict) and o.get('status') == 'completed' for o in outputs.values())
    result = {'status': 'OK' if ok else 'NO_BIMODAL_TILE', 'pre': dates['pre'],
              'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
