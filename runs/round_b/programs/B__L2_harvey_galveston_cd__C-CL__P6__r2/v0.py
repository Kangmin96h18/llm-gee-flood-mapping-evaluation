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
    both = pre.mask().And(post.mask()).And(county.mask())
    d = post.subtract(pre).updateMask(both)
    tr = cfg['window_transform']
    geom = ee.Geometry.Rectangle(
        [tr[2], tr[5] - cfg['height'] * 10, tr[2] + cfg['width'] * 10, tr[5]],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    stacked = ee.Image.cat(d.rename('d'), d.multiply(d).rename('d2'))
    r = stacked.reduceRegion(
        reducer=ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
        if False else None, geometry=geom) if False else None
    cnt = d.rename('d').reduceRegion(reducer=ee.Reducer.count().unweighted(), geometry=geom,
                                     crs=cfg['crs'], crsTransform=tr, maxPixels=100000000,
                                     tileScale=4, bestEffort=False)
    sm = stacked.reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=geom,
                              crs=cfg['crs'], crsTransform=tr, maxPixels=100000000,
                              tileScale=4, bestEffort=False)
    res = ee.Dictionary({'c': cnt, 's': sm}).getInfo()
    n = int(res['c'].get('d') or 0)
    sd = float(res['s'].get('d') or 0)
    sd2 = float(res['s'].get('d2') or 0)
    if n == 0:
        sd = sd2 = 0
    out = cd_threshold(n, sd, sd2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if out['status'] == 'OK':
        flood = d.lt(out['threshold']).And(permanent.Not()).unmask(0)
        flood = flood.updateMask(both.unmask(0)).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': out['status'], 'n': n, 'sum_d': sd, 'sum_d2': sd2,
              'mean': out['mean'], 'std': out['std'], 'threshold': out['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
