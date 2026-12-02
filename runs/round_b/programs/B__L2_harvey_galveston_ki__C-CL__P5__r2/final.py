import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    lo, hi = threshold_range
    nores = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    c = [float(v) for v in counts]
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = sum(c)
    if B < 2 or total <= 0:
        return nores
    best = []
    for s in range(B - 1):
        if not (lo <= bin_edges[s + 1] <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        n0, n1 = sum(c0), sum(c1)
        p0, p1 = n0 / total, n1 / total
        m0 = sum(a * b for a, b in zip(c0, x[:s + 1])) / n0
        m1 = sum(a * b for a, b in zip(c1, x[s + 1:])) / n1
        v0 = sum(a * (b - m0) ** 2 for a, b in zip(c0, x[:s + 1])) / n0
        v1 = sum(a * (b - m1) ** 2 for a, b in zip(c1, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        J = 1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return nores
    jmin = min(j for _, j in best)
    for s, J in best:
        if J <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(bin_edges[s + 1]),
                    'criterion': float(J)}
    return nores


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    W, H = cfg['width'], cfg['height']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top + tr[4] * H, left + tr[0] * W, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    dates, water = {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = img.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
            geometry=geom, crs=cfg['crs'], crsTransform=tr,
            maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
            bestEffort=False).getInfo()
        h = (raw or {}).get('VV')
        if not h:
            counts = [0] * 256
        else:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            counts = [0] * 256
            for i, (l, n) in enumerate(h):
                idx = int(round((l + 40) * 256 / 50))
                if idx != i:
                    raise ValueError('malformed histogram')
                counts[idx] = n
            counts = [int(v) if float(v).is_integer() else v for v in counts]
        res = kittler_split(counts, edges, cfg['threshold_range'])
        res = dict(res)
        res['histogram_counts'] = counts
        dates[d] = res
        if res['status'] == 'OK':
            water[d] = img.lt(res['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
        known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
                 .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
        permanent = wc.eq(3).unmask(0)
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if both else 'NO_VALID_SPLIT',
              'pre': {k: dates['pre'][k] for k in ('status', 'split_index', 'threshold', 'criterion', 'histogram_counts')},
              'post': {k: dates['post'][k] for k in ('status', 'split_index', 'threshold', 'criterion', 'histogram_counts')},
              'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
