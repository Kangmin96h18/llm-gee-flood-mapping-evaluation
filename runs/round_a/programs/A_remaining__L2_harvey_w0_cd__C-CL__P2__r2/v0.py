import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {'status': 'OK', 'mean': mean, 'std': std, 'threshold': mean - float(k) * std}


def region(cfg):
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    w, h = cfg['width'], cfg['height']
    return ee.Geometry.Rectangle([left, top + tr[4] * h, left + tr[0] * w, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    d = post.subtract(pre)
    both = pre.mask().And(post.mask()).And(county.mask())
    dm = d.updateMask(both)
    stats_img = ee.Image.cat([dm.rename('d'), dm.multiply(dm).rename('d2')])
    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=False)
    # count of d, sum of d, sum of d2
    r = ee.Image.cat([dm.rename('d'), dm.multiply(dm).rename('d2')]).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=region(cfg), crs=cfg['crs'],
        crsTransform=cfg['window_transform'], maxPixels=100000000,
        tileScale=4, bestEffort=False)
    c = dm.rename('d').reduceRegion(
        reducer=ee.Reducer.count(), geometry=region(cfg), crs=cfg['crs'],
        crsTransform=cfg['window_transform'], maxPixels=100000000,
        tileScale=4, bestEffort=False)
    both_res = ee.Dictionary({'n': c.get('d'), 's': r.get('d'), 's2': r.get('d2')}).getInfo()
    n = int(both_res.get('n') or 0)
    sum_d = float(both_res.get('s') or 0.0)
    sum_d2 = float(both_res.get('s2') or 0.0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    res = cd_threshold(n, sum_d, sum_d2, cfg['k'])

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).unmask(0)
        flood = flood.where(permanent, 0)
        flood = flood.updateMask(both.And(known).And(county.mask()))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    flood = flood.toUint8()
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': sum_d, 'sum_d2': sum_d2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
