import json, math
from pathlib import Path
import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {'status': 'OK', 'mean': float(mean), 'std': float(std),
            'threshold': float(mean - k * std)}


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    d = post.subtract(pre).rename('D').updateMask(county)
    stack = ee.Image.cat(d.rename('n'), d.rename('s'), d.pow(2).rename('s2'))
    reducer = (ee.Reducer.count().unweighted().forEach(['n'])
               .combine(ee.Reducer.sum().unweighted().forEach(['s', 's2']), sharedInputs=False))
    # count only for n, sums for s, s2
    reducer = ee.Reducer.count().unweighted().setOutputs(['n'])
    r = ee.Image.cat(d.rename('n')).reduceRegion(
        reducer=ee.Reducer.count().unweighted(), geometry=geom, crs=cfg['crs'],
        crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
    r2 = ee.Image.cat(d.rename('s'), d.pow(2).rename('s2')).reduceRegion(
        reducer=ee.Reducer.sum().unweighted(), geometry=geom, crs=cfg['crs'],
        crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
    out = ee.Dictionary({'n': r.get('n'), 's': r2.get('s'), 's2': r2.get('s2')}).getInfo()
    n = int(out.get('n') or 0)
    sd = float(out.get('s') or 0.0) if n else 0.0
    sd2 = float(out.get('s2') or 0.0) if n else 0.0
    res = cd_threshold(n, sd, sd2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': sd, 'sum_d2': sd2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
