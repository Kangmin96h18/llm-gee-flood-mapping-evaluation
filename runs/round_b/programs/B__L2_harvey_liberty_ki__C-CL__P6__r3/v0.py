import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    if B < 1 or len(bin_edges) != B + 1:
        raise ValueError("bad histogram layout")
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    if any((not math.isfinite(v)) or v < 0 for v in c) or any(not math.isfinite(v) for v in e):
        raise ValueError("non-finite or negative values")
    if any(e[i + 1] <= e[i] for i in range(B)):
        raise ValueError("edges not increasing")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    none = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    total = sum(c)
    if total <= 0:
        return none
    x = [(e[i] + e[i + 1]) / 2.0 for i in range(B)]
    best = []
    for s in range(B - 1):
        if not (lo <= e[s + 1] <= hi):
            continue
        a, b = range(0, s + 1), range(s + 1, B)
        if sum(1 for i in a if c[i] > 0) < 2 or sum(1 for i in b if c[i] > 0) < 2:
            continue
        n0 = sum(c[i] for i in a)
        n1 = sum(c[i] for i in b)
        m0 = sum(c[i] * x[i] for i in a) / n0
        m1 = sum(c[i] * x[i] for i in b) / n1
        v0 = sum(c[i] * (x[i] - m0) ** 2 for i in a) / n0
        v1 = sum(c[i] * (x[i] - m1) ** 2 for i in b) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        p0, p1 = n0 / (n0 + n1), n1 / (n0 + n1)
        J = (1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jmin = min(j for _, j in best)
    for s, J in best:
        if J <= jmin + 1e-12:
            return {"status": "OK", "split_index": int(s), "threshold": float(e[s + 1]),
                    "criterion": float(J)}
    return none


def _counts_from_raw(raw):
    if raw is None or len(raw) == 0:
        return [0] * 256
    if len(raw) != 256 or any(len(p) != 2 for p in raw):
        raise ValueError("malformed histogram")
    out = []
    for p in raw:
        v = float(p[1])
        if not math.isfinite(v) or v < 0:
            raise ValueError("malformed histogram")
        out.append(int(v) if v == int(v) else v)
    return out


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
    dates, water, vvs = {}, {}, {}
    for d in ('pre', 'post'):
        vv = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        vvs[d] = vv
        raw = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
            geometry=geom, crs=cfg['crs'], crsTransform=cfg['window_transform'],
            maxPixels=100000000, tileScale=4, bestEffort=False).getInfo().get('VV')
        counts = _counts_from_raw(raw)
        r = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = {'status': r['status'], 'split_index': r['split_index'],
                    'threshold': r['threshold'], 'criterion': r['criterion'],
                    'histogram_counts': counts}
        if r['status'] == 'OK':
            water[d] = vv.lt(r['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    both = all(dates[d]['status'] == 'OK' for d in dates)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if both:
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    done = all(o.get('status') == 'completed' for o in outputs.values())
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if (both and done) else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
