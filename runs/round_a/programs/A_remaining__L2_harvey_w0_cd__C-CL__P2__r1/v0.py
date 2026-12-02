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
    valid = pre.mask().And(post.mask()).And(county.mask())
    d = post.subtract(pre).updateMask(valid)
    d = d.updateMask(county)
    stats_img = ee.Image.cat([d.rename('d'), d.multiply(d).rename('d2')])
    reducer = (ee.Reducer.count().unweighted()
               .combine(ee.Reducer.sum().unweighted(), sharedInputs=False))
    # separate named outputs via per-band reducers
    red = ee.Reducer.count().unweighted().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True)
    r = stats_img.select(['d']).reduceRegion(
        reducer=red, geometry=region(cfg), crs=cfg['crs'],
        crsTransform=cfg['window_transform'], maxPixels=100000000,
        tileScale=4, bestEffort=False).getInfo()
    r2 = stats_img.select(['d2']).reduceRegion(
        reducer=ee.Reducer.sum().unweighted(), geometry=region(cfg), crs=cfg['crs'],
        crsTransform=cfg['window_transform'], maxPixels=100000000,
        tileScale=4, bestEffort=False).getInfo()
    n = int(r.get('d_count') or 0)
    sum_d = float(r.get('d_sum') or 0) if n > 0 else 0
    sum_d2 = float(r2.get('d2') if r2.get('d2') is not None else r2.get('d2_sum') or 0) if n > 0 else 0
    res = cd_threshold(n, sum_d, sum_d2, cfg['k'])

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0).unmask(0))))
    known = known.And(wc.eq(0).unmask(0).Not().Or(ee.Image(0).eq(1)).Not().Or(ee.Image(1)).And(ee.Image(1)))
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0).unmask(0))))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).updateMask(known)
        flood = flood.where(permanent, 0).updateMask(known.And(d.mask()))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': sum_d, 'sum_d2': sum_d2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
