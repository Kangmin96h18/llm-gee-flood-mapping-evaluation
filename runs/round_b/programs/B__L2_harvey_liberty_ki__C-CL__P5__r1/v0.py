import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    c = [float(v) for v in counts]
    B = len(c)
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    if B < 2 or sum(c) <= 0:
        return none
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = math.fsum(c)
    Js = {}
    for s in range(B - 1):
        e = bin_edges[s + 1]
        if not (lo <= e <= hi):
            continue
        a, b = c[:s + 1], c[s + 1:]
        if sum(1 for v in a if v > 0) < 2 or sum(1 for v in b if v > 0) < 2:
            continue
        n0, n1 = math.fsum(a), math.fsum(b)
        m0 = math.fsum(v * xv for v, xv in zip(a, x[:s + 1])) / n0
        m1 = math.fsum(v * xv for v, xv in zip(b, x[s + 1:])) / n1
        v0 = math.fsum(v * (xv - m0) ** 2 for v, xv in zip(a, x[:s + 1])) / n0
        v1 = math.fsum(v * (xv - m1) ** 2 for v, xv in zip(b, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        P0, P1 = n0 / total, n1 / total
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        return none
    jm = min(Js.values())
    for s in sorted(Js):
        if Js[s] <= jm + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(bin_edges[s + 1]),
                    'criterion': float(Js[s])}
    return none


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    right = left + cfg['width'] * tr[0]
    bottom = top + cfg['height'] * tr[4]
    geom = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    dates, water = {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=geom, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
        h = (raw or {}).get('VV')
        counts = [0] * 256
        if h:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            for i, pair in enumerate(h):
                counts[i] = int(round(pair[1]))
        r = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = {'status': r['status'], 'split_index': r['split_index'], 'threshold': r['threshold'],
                    'criterion': r['criterion'], 'histogram_counts': counts}
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold'])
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
    result = {'task_id': cfg['task_id'], 'status': 'OK' if both else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
