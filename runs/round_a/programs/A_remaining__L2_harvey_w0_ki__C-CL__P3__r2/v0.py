import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    lo, hi = threshold_range
    none = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    c = [float(v) for v in counts]
    total = sum(c)
    if B < 2 or total <= 0:
        return none
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    best = []
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if not (lo <= t <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        x0, x1 = x[:s + 1], x[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        n0, n1 = sum(c0), sum(c1)
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = sum(a * b for a, b in zip(c0, x0)) / n0
        m1 = sum(a * b for a, b in zip(c1, x1)) / n1
        v0 = sum(a * (b - m0) ** 2 for a, b in zip(c0, x0)) / n0
        v1 = sum(a * (b - m1) ** 2 for a, b in zip(c1, x1)) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        p0, p1 = n0 / total, n1 / total
        J = 1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jmin = min(j for _, j in best)
    for s, J in best:
        if J <= jmin + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(bin_edges[s + 1]), "criterion": float(J)}
    return none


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
    imgs, res, counts_all = {}, {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        imgs[d] = img
        r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                             geometry=geom, crs=cfg['crs'], crsTransform=tr,
                             maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
        raw = (r or {}).get('VV')
        counts = [0.0] * 256
        if raw:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            for i, row in enumerate(raw):
                counts[i] = float(row[1])
        counts_all[d] = counts
        res[d] = kittler_split(counts, edges, cfg['threshold_range'])

    def water_of(d):
        if res[d]['status'] == 'OK':
            return imgs[d].lt(res[d]['threshold'])
        return ee.Image(0).updateMask(ee.Image(0)).rename('VV')

    water = {d: water_of(d) for d in ('pre', 'post')}
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both_ok = res['pre']['status'] == 'OK' and res['post']['status'] == 'OK'
    if both_ok:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename('VV')
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}

    def fmt(d):
        r = res[d]
        return {'status': r['status'], 'split_index': r['split_index'],
                'threshold': r['threshold'], 'criterion': r['criterion'],
                'histogram_counts': [int(v) if float(v).is_integer() else v for v in counts_all[d]]}
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if both_ok else 'NO_VALID_SPLIT',
              'pre': fmt('pre'), 'post': fmt('post'), 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
