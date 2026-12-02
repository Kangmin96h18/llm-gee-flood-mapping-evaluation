import json, math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    lo, hi = threshold_range
    res = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = float(sum(counts))
    if total <= 0:
        return res
    Js = {}
    for s in range(B - 1):
        if not (lo <= bin_edges[s + 1] <= hi):
            continue
        c0, c1 = counts[:s + 1], counts[s + 1:]
        if sum(1 for c in c0 if c > 0) < 2 or sum(1 for c in c1 if c > 0) < 2:
            continue
        n0 = float(sum(c0)); n1 = float(sum(c1))
        P0 = n0 / total; P1 = n1 / total
        m0 = sum(c * v for c, v in zip(c0, x[:s + 1])) / n0
        m1 = sum(c * v for c, v in zip(c1, x[s + 1:])) / n1
        v0 = sum(c * (v - m0) ** 2 for c, v in zip(c0, x[:s + 1])) / n0
        v1 = sum(c * (v - m1) ** 2 for c, v in zip(c1, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        return res
    jmin = min(Js.values())
    for s in sorted(Js):
        if Js[s] <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s),
                    'threshold': float(bin_edges[s + 1]), 'criterion': float(Js[s])}
    return res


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
    dates, water = {}, {}
    for d in ('pre', 'post'):
        img = ee.Image(cfg[d + '_id']).select('VV').updateMask(county)
        out = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                               geometry=geom, crs=cfg['crs'], crsTransform=tr,
                               maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'],
                               bestEffort=False).getInfo()
        raw = (out or {}).get('VV')
        counts = [0.0] * 256
        if raw:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            for i, (l, c) in enumerate(raw):
                counts[i] = float(c)
        r = kittler_split(counts, edges, cfg['threshold_range'])
        dates[d] = {'status': r['status'], 'split_index': r['split_index'],
                    'threshold': r['threshold'], 'criterion': r['criterion'],
                    'histogram_counts': [int(c) if float(c).is_integer() else c for c in counts]}
        if r['status'] == 'OK':
            water[d] = img.lt(r['threshold'])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))
    both = all(dates[d]['status'] == 'OK' for d in dates)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county)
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
