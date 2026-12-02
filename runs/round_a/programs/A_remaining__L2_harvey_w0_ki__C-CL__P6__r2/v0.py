import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    nb = len(counts)
    lo, hi = threshold_range
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    c = [float(v) for v in counts]
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(nb)]
    total = sum(c)
    if nb < 2 or total <= 0:
        return none
    best = []
    for s in range(nb - 1):
        if not (lo <= bin_edges[s + 1] <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        w0, w1 = sum(c0), sum(c1)
        m0 = sum(v * xi for v, xi in zip(c0, x[:s + 1])) / w0
        m1 = sum(v * xi for v, xi in zip(c1, x[s + 1:])) / w1
        v0 = sum(v * (xi - m0) ** 2 for v, xi in zip(c0, x[:s + 1])) / w0
        v1 = sum(v * (xi - m1) ** 2 for v, xi in zip(c1, x[s + 1:])) / w1
        if not (v0 > 0 and v1 > 0):
            continue
        p0, p1 = w0 / total, w1 / total
        J = 1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jmin = min(j for _, j in best)
    for s, j in best:
        if j <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s),
                    'threshold': float(bin_edges[s + 1]), 'criterion': float(j)}
    return none


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    rect = ee.Geometry.Rectangle([left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    dates, water, hists = {}, {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=rect, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=100000000, tileScale=4, bestEffort=False).getInfo().get('VV')
        if not raw:
            counts = [0] * 256
        else:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            counts = [c[1] for c in raw]
            counts = [int(v) if float(v).is_integer() else v for v in counts]
        r = kittler_split(counts, edges, cfg['threshold_range'])
        r['histogram_counts'] = counts
        dates[d] = r
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold'])
        else:
            water[d] = img.multiply(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = water['post'].multiply(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if both else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
