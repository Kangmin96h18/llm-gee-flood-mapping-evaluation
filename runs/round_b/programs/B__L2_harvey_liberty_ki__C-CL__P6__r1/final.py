import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    if sum(c) <= 0:
        return none
    x = [(e[i] + e[i + 1]) / 2.0 for i in range(B)]
    total = sum(c)
    best = {}
    for s in range(0, B - 1):
        if not (lo <= e[s + 1] <= hi):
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
            best[s] = J
    if not best:
        return none
    jm = min(best.values())
    s = min(k for k, v in best.items() if v <= jm + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': float(e[s + 1]), 'criterion': float(best[s])}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    right = left + tr[0] * cfg['width']
    bottom = top + tr[4] * cfg['height']
    geom = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    dates, water = {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=geom, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
        h = raw.get('VV') if raw else None
        if not h:
            counts = [0] * 256
        else:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            counts = []
            for pair in h:
                v = float(pair[1])
                counts.append(int(v) if v == int(v) else v)
        r = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = {'status': r['status'], 'split_index': r['split_index'], 'threshold': r['threshold'],
                    'criterion': r['criterion'], 'histogram_counts': counts}
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(county).updateMask(ee.Image(0)).rename('VV')
    both = all(dates[d]['status'] == 'OK' for d in dates)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(county).updateMask(ee.Image(0)).rename('VV')
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'], 'status': 'OK' if both else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
