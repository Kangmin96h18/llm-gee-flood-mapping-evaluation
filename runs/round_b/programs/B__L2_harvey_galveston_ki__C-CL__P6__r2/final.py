import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    c = [float(v) for v in counts]
    B = len(c)
    e = [float(v) for v in bin_edges]
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    if B < 2 or sum(c) <= 0:
        return none
    x = [(e[i] + e[i + 1]) / 2.0 for i in range(B)]
    total = math.fsum(c)
    best = []
    for s in range(B - 1):
        if not (lo <= e[s + 1] <= hi):
            continue
        stats = []
        ok = True
        for a, b in ((0, s + 1), (s + 1, B)):
            cc = c[a:b]
            xx = x[a:b]
            if sum(1 for v in cc if v > 0) < 2:
                ok = False
                break
            n = math.fsum(cc)
            m = math.fsum(v * w for v, w in zip(cc, xx)) / n
            var = math.fsum(v * (w - m) ** 2 for v, w in zip(cc, xx)) / n
            if not (var > 0):
                ok = False
                break
            stats.append((n / total, var))
        if not ok:
            continue
        (p0, v0), (p1, v1) = stats
        J = (1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jmin = min(j for _, j in best)
    for s, j in best:
        if j <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(e[s + 1]), 'criterion': float(j)}
    return none


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    W, H = cfg['width'], cfg['height']
    rect = ee.Geometry.Rectangle([tr[2], tr[5] - H * 10, tr[2] + W * 10, tr[5]],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    dates, water = {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=rect, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
                               bestEffort=False).getInfo()
        h = (raw or {}).get('VV')
        counts = [0] * 256
        if h:
            if len(h) != 256:
                raise ValueError('malformed histogram')
            for i, row in enumerate(h):
                counts[i] = row[1]
        counts = [int(v) if float(v).is_integer() else float(v) for v in counts]
        r = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = {'status': r['status'], 'split_index': r['split_index'],
                    'threshold': r['threshold'], 'criterion': r['criterion'],
                    'histogram_counts': counts}
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold'])
        else:
            water[d] = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'], 'status': 'OK' if both else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
