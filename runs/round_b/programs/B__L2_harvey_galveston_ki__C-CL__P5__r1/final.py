import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    lo, hi = threshold_range
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    c = [float(v) for v in counts]
    best = []
    for s in range(B - 1):
        if not (lo <= bin_edges[s + 1] <= hi):
            continue
        j = []
        ok = True
        stats = []
        for rng in (range(0, s + 1), range(s + 1, B)):
            idx = list(rng)
            if sum(1 for i in idx if c[i] > 0) < 2:
                ok = False
                break
            n = math.fsum(c[i] for i in idx)
            m = math.fsum(c[i] * x[i] for i in idx) / n
            v = math.fsum(c[i] * (x[i] - m) ** 2 for i in idx) / n
            if not (v > 0):
                ok = False
                break
            stats.append((n, v))
        if not ok:
            continue
        tot = stats[0][0] + stats[1][0]
        J = 1.0
        for n, v in stats:
            P = n / tot
            J += 2 * P * math.log(math.sqrt(v)) - 2 * P * math.log(P)
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jmin = min(J for _, J in best)
    for s, J in best:
        if J <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(bin_edges[s + 1]), 'criterion': float(J)}
    return none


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
    dates, water = {}, {}
    imgs = {}
    for d in ('pre', 'post'):
        imgs[d] = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        raw = imgs[d].reduceRegion(
            reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
            geometry=geom, crs=cfg['crs'], crsTransform=tr,
            maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
        h = (raw or {}).get('VV')
        counts = [0] * 256
        if h:
            if len(h) != 256 or any(len(p) != 2 for p in h):
                raise ValueError('malformed histogram')
            for i, p in enumerate(h):
                k = int(round((p[0] + 40) * 256 / 50))
                if k != i:
                    raise ValueError('malformed histogram')
                counts[k] = p[1]
        counts = [int(v) if float(v).is_integer() else float(v) for v in counts]
        r = kittler_split(counts, edges, cfg['threshold_range'])
        r = dict(r)
        r['histogram_counts'] = counts
        dates[d] = r
        if r['status'] == 'OK':
            water[d] = imgs[d].lt(r['threshold'])
        else:
            water[d] = imgs[d].multiply(0).updateMask(ee.Image(0))
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both = all(dates[d]['status'] == 'OK' for d in dates)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = imgs['pre'].multiply(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if both else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    for d in ('pre', 'post'):
        result[d] = {k: dates[d][k] for k in ('status', 'split_index', 'threshold', 'criterion', 'histogram_counts')}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
