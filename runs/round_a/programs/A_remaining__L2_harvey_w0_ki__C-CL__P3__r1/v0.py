import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    lo, hi = threshold_range
    nores = {'status': 'NO_VALID_SPLIT', 'split_index': None,
             'threshold': None, 'criterion': None}
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = float(sum(counts))
    if B < 2 or total <= 0:
        return nores
    best = []
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if not (lo <= t <= hi):
            continue
        c0, c1 = counts[:s + 1], counts[s + 1:]
        if sum(1 for c in c0 if c > 0) < 2 or sum(1 for c in c1 if c > 0) < 2:
            continue
        n0 = float(sum(c0))
        n1 = float(sum(c1))
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = sum(c * xi for c, xi in zip(c0, x[:s + 1])) / n0
        m1 = sum(c * xi for c, xi in zip(c1, x[s + 1:])) / n1
        v0 = sum(c * (xi - m0) ** 2 for c, xi in zip(c0, x[:s + 1])) / n0
        v1 = sum(c * (xi - m1) ** 2 for c, xi in zip(c1, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        p0, p1 = n0 / total, n1 / total
        J = (1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return nores
    jmin = min(j for _, j in best)
    for s, j in best:
        if j <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s),
                    'threshold': float(bin_edges[s + 1]), 'criterion': float(j)}
    return nores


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
    images, dates, water = {}, {}, {}
    for d in ('pre', 'post'):
        images[d] = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = images[d].reduceRegion(
            reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
            geometry=geom, crs=cfg['crs'], crsTransform=tr,
            maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
        h = raw.get('VV') if raw else None
        counts = [0.0] * 256
        if h:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            for i, row in enumerate(h):
                counts[i] = float(row[1])
        counts = [int(c) if float(c).is_integer() else c for c in counts]
        r = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = {'status': r['status'], 'split_index': r['split_index'],
                    'threshold': r['threshold'], 'criterion': r['criterion'],
                    'histogram_counts': counts}
        if r['status'] == 'OK':
            water[d] = images[d].lt(r['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0)).updateMask(county)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both_ok = all(dates[d]['status'] == 'OK' for d in dates)
    if both_ok:
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).updateMask(county)
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if both_ok else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')


if __name__ == '__main__':
    main()
