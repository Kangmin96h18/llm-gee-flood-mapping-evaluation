import json, math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {'status': 'OK', 'mean': float(mean), 'std': float(std), 'threshold': float(mean - k * std)}


def main():
    import ee
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    tr = cfg['window_transform']
    w, h = cfg['width'], cfg['height']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    d = post.subtract(pre).rename('D')
    dm = d.updateMask(county).updateMask(pre.mask()).updateMask(post.mask())
    stats_img = ee.Image.cat(dm.rename('d'), dm.multiply(dm).rename('d2'))
    red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
    # count and sums are separate bands; use per-band reducers
    cnt = dm.rename('n').reduceRegion(reducer=ee.Reducer.count().unweighted(), geometry=geom,
        crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
    sums = stats_img.reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=geom,
        crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
    both = ee.Dictionary(cnt).combine(ee.Dictionary(sums)).getInfo()
    n = int(both.get('n') or 0)
    sd = float(both.get('d') or 0.0)
    sd2 = float(both.get('d2') or 0.0)
    if n == 0:
        sd, sd2 = 0, 0
    res = cd_threshold(n, sd, sd2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    valid = pre.mask().And(post.mask()).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).unmask(0)
        flood = flood.updateMask(known.And(valid))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': sd, 'sum_d2': sd2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
