import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    lo, hi = threshold_range
    best = []
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    for s in range(B - 1):
        e = bin_edges[s + 1]
        if not (lo <= e <= hi):
            continue
        c0, c1 = counts[:s + 1], counts[s + 1:]
        if sum(1 for c in c0 if c > 0) < 2 or sum(1 for c in c1 if c > 0) < 2:
            continue
        w0, w1 = float(sum(c0)), float(sum(c1))
        tot = w0 + w1
        m0 = sum(c * xi for c, xi in zip(c0, x[:s + 1])) / w0
        m1 = sum(c * xi for c, xi in zip(c1, x[s + 1:])) / w1
        v0 = sum(c * (xi - m0) ** 2 for c, xi in zip(c0, x[:s + 1])) / w0
        v1 = sum(c * (xi - m1) ** 2 for c, xi in zip(c1, x[s + 1:])) / w1
        if not (v0 > 0 and v1 > 0):
            continue
        p0, p1 = w0 / tot, w1 / tot
        J = (1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        best.append((s, J))
    if not best:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    jmin = min(j for _, j in best)
    for s, j in best:
        if j <= jmin + 1e-12:
            return {"status": "OK", "split_index": int(s), "threshold": float(bin_edges[s + 1]),
                    "criterion": float(j)}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    W, H = cfg['width'], cfg['height']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - H * 10, left + W * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]
    res, water = {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').toDouble().updateMask(county)
        raw = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=geom, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
                               bestEffort=False).getInfo().get('VV')
        if not raw:
            counts = [0] * 256
        else:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            counts = [0] * 256
            for l, c in raw:
                counts[int(round((l + 40) * 256 / 50))] = c
            counts = [int(round(c)) if float(c).is_integer() else c for c in counts]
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
    both = res['pre']['status'] == 'OK' and res['post']['status'] == 'OK'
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
