import json, math
from pathlib import Path

def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    nores = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    lo, hi = threshold_range
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(B)]
    c = [float(v) for v in counts]
    total = sum(c)
    if total <= 0:
        return nores
    best = []
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if not (lo <= t <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        n0, n1 = sum(c0), sum(c1)
        P0, P1 = n0 / total, n1 / total
        m0 = sum(a * b for a, b in zip(c0, x[:s + 1])) / n0
        m1 = sum(a * b for a, b in zip(c1, x[s + 1:])) / n1
        v0 = sum(a * (b - m0) ** 2 for a, b in zip(c0, x[:s + 1])) / n0
        v1 = sum(a * (b - m1) ** 2 for a, b in zip(c1, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return nores
    jm = min(j for _, j in best)
    for s, j in best:
        if j <= jm + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(bin_edges[s + 1]), 'criterion': float(j)}
    return nores

def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    dates, water, vv = {}, {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        vv[d] = img
        raw = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=geom, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=100000000, tileScale=4, bestEffort=False).getInfo().get('VV')
        counts = [0.0] * 256
        if raw:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            counts = [float(r[1]) for r in raw]
        res = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = dict(res)
        dates[d]['histogram_counts'] = [int(v) if float(v).is_integer() else v for v in counts]
        if res['status'] == 'OK':
            water[d] = img.lt(res['threshold'])
        else:
            water[d] = img.multiply(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both_ok = all(dates[d]['status'] == 'OK' for d in dates)
    flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    if not both_ok:
        flood = flood.updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'], 'status': 'OK' if both_ok else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')

if __name__ == '__main__':
    main()
