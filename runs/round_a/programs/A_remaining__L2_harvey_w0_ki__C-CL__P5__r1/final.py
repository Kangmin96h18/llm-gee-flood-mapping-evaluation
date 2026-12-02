import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    c = [float(v) for v in counts]
    B = len(c)
    lo, hi = threshold_range
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    if B < 2 or sum(c) <= 0:
        return none
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = sum(c)
    best = []
    for s in range(B - 1):
        if not (lo <= bin_edges[s + 1] <= hi):
            continue
        c0, x0 = c[:s + 1], x[:s + 1]
        c1, x1 = c[s + 1:], x[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        n0, n1 = sum(c0), sum(c1)
        P0, P1 = n0 / total, n1 / total
        m0 = sum(a * b for a, b in zip(c0, x0)) / n0
        m1 = sum(a * b for a, b in zip(c1, x1)) / n1
        v0 = sum(a * (b - m0) ** 2 for a, b in zip(c0, x0)) / n0
        v1 = sum(a * (b - m1) ** 2 for a, b in zip(c1, x1)) / n1
        if not (v0 > 0 and v1 > 0 and P0 > 0 and P1 > 0):
            continue
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jmin = min(j for _, j in best)
    for s, j in best:
        if j <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(bin_edges[s + 1]),
                    'criterion': float(j)}
    return none


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle(
        [left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    res, water = {}, {}
    imgs = {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        imgs[d] = img
        raw = img.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
            geometry=geom, crs=cfg['crs'], crsTransform=tr,
            maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
        h = (raw or {}).get('VV')
        counts = [0] * 256
        if h:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            for l, n in h:
                i = int(round((l + 40) * 256 / 50))
                counts[i] = n
        counts = [int(v) if float(v).is_integer() else float(v) for v in counts]
        r = kittler_split(counts, edges, cfg['threshold_range'])
        r['histogram_counts'] = counts
        res[d] = r
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(res[d]['status'] == 'OK' for d in res)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    out = {'task_id': cfg['task_id'], 'status': 'OK' if both else 'NO_VALID_SPLIT'}
    for d in ('pre', 'post'):
        r = res[d]
        out[d] = {'status': r['status'], 'split_index': r['split_index'], 'threshold': r['threshold'],
                  'criterion': r['criterion'], 'histogram_counts': r['histogram_counts']}
    out['outputs'] = outputs
    Path('result.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
