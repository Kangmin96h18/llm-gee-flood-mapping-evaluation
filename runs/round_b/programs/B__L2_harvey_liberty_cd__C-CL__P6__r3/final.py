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
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    d = post.subtract(pre).rename('D')
    dm = d.updateMask(county)  # mask propagates from pre/post
    stats_img = ee.Image.cat(dm.rename('n'), dm.rename('s'), dm.multiply(dm).rename('s2'))
    reducer = ee.Reducer.count().unweighted().forEachBand(stats_img.select(['n'])) if False else None
    cnt = dm.reduceRegion(reducer=ee.Reducer.count().unweighted(), geometry=geom, crs=cfg['crs'],
                          crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
    sm = ee.Image.cat(dm.rename('sum_d'), dm.multiply(dm).rename('sum_d2')).reduceRegion(
        reducer=ee.Reducer.sum().unweighted(), geometry=geom, crs=cfg['crs'],
        crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
    both = ee.Dictionary({'c': cnt, 's': sm}).getInfo()
    n = int(both['c'].get('D') or 0)
    sum_d = float(both['s'].get('sum_d') or 0) if n > 0 else 0
    sum_d2 = float(both['s'].get('sum_d2') or 0) if n > 0 else 0
    res = cd_threshold(n, sum_d, sum_d2, cfg['k'])

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = dm.lt(res['threshold']).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    out = {'status': res['status'], 'n': n, 'sum_d': sum_d if n else 0, 'sum_d2': sum_d2 if n else 0,
           'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
           'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
