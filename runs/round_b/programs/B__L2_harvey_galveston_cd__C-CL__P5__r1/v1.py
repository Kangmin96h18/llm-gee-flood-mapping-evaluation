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
    return {'status': 'OK', 'mean': float(mean), 'std': float(std), 'threshold': float(mean - k * std)}


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    d = post.subtract(pre).updateMask(county)
    stack = ee.Image.cat([d.rename('d'), d.pow(2).rename('d2')])
    red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    red = ee.Reducer.sum().unweighted()
    r = stack.reduceRegion(reducer=ee.Reducer.sum().unweighted(),
                           geometry=geom, crs=cfg['crs'], crsTransform=tr,
                           maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
    rc = d.reduceRegion(reducer=ee.Reducer.count().unweighted(),
                        geometry=geom, crs=cfg['crs'], crsTransform=tr,
                        maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
    n = int(rc.get('d') or 0)
    sd = float(r.get('d') or 0)
    sd2 = float(r.get('d2') or 0)
    if n == 0:
        sd = sd2 = 0
    res = cd_threshold(n, sd, sd2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not())
        flood = flood.updateMask(known).updateMask(d.mask())
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood.rename('flood'), 'flood')
    out = {'status': res['status'], 'n': n, 'sum_d': sd, 'sum_d2': sd2,
           'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
           'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
