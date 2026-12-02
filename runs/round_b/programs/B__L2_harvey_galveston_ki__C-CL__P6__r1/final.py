import json, math
from pathlib import Path
import numpy as np


def kittler_split(counts, bin_edges, threshold_range):
    nores = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    c = np.asarray(counts, dtype=float)
    e = np.asarray(bin_edges, dtype=float)
    B = len(c)
    lo, hi = threshold_range
    x = (e[:-1] + e[1:]) / 2.0
    pos = c > 0
    Js = []
    for s in range(B - 1):
        t = e[s + 1]
        if not (lo <= t <= hi):
            continue
        if pos[:s + 1].sum() < 2 or pos[s + 1:].sum() < 2:
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        n0, n1 = c0.sum(), c1.sum()
        tot = n0 + n1
        P0, P1 = n0 / tot, n1 / tot
        m0 = (c0 * x[:s + 1]).sum() / n0
        m1 = (c1 * x[s + 1:]).sum() / n1
        v0 = (c0 * (x[:s + 1] - m0) ** 2).sum() / n0
        v1 = (c1 * (x[s + 1:] - m1) ** 2).sum() / n1
        if not (v0 > 0 and v1 > 0):
            continue
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            Js.append((s, J))
    if not Js:
        return nores
    jmin = min(j for _, j in Js)
    for s, J in Js:
        if J <= jmin + 1e-12:
            return {'status': 'OK', 'split_index': int(s), 'threshold': float(e[s + 1]), 'criterion': float(J)}
    return nores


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
                               bestEffort=False).getInfo().get('VV')
        counts = [0] * 256
        if raw:
            if len(raw) != 256:
                raise ValueError('malformed histogram')
            for left, cnt in raw:
                i = int(round((left + 40) * 256 / 50))
                if not 0 <= i < 256:
                    raise ValueError('malformed histogram')
                counts[i] = cnt
        counts = [int(v) if float(v).is_integer() else float(v) for v in counts]
        res = kittler_split(counts, edges, cfg['threshold_range'])
        res['histogram_counts'] = counts
        dates[d] = res
        if res['status'] == 'OK':
            water[d] = img.lt(res['threshold'])
        else:
            water[d] = img.multiply(0).updateMask(ee.Image(0))
    both = all(dates[d]['status'] == 'OK' for d in dates)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if both:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = water['post'].multiply(0).updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    out = {'task_id': cfg['task_id'],
           'status': 'OK' if both else 'NO_VALID_SPLIT',
           'pre': {k: dates['pre'][k] for k in ('status', 'split_index', 'threshold', 'criterion', 'histogram_counts')},
           'post': {k: dates['post'][k] for k in ('status', 'split_index', 'threshold', 'criterion', 'histogram_counts')},
           'outputs': outputs}
    Path('result.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
