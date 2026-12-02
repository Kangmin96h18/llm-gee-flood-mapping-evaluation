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
    tr = cfg['window_transform']
    w, h = cfg['width'], cfg['height']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    both = pre.mask().And(post.mask()).And(county.mask())
    d = post.subtract(pre).updateMask(both).rename('D')
    stats_img = ee.Image.cat([d.rename('n'), d.rename('s'), d.multiply(d).rename('s2')])
    red = (ee.Reducer.count().forEachBand(stats_img.select(['n']))
           .combine(ee.Reducer.sum().forEachBand(stats_img.select(['s', 's2'])), sharedInputs=False)) \
        if False else None
    args = {'geometry': geom, 'crs': cfg['crs'], 'crsTransform': tr,
            'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}
    cnt = d.reduceRegion(reducer=ee.Reducer.count().unweighted(), **args).getInfo()
    sm = ee.Image.cat([d.rename('s'), d.multiply(d).rename('s2')]).reduceRegion(
        reducer=ee.Reducer.sum().unweighted(), **args).getInfo()
    n = int(cnt.get('D') or 0)
    sum_d = float(sm.get('s') or 0) if n > 0 else 0
    sum_d2 = float(sm.get('s2') or 0) if n > 0 else 0
    res = cd_threshold(n, sum_d, sum_d2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).unmask(0)
        flood = flood.where(permanent, 0)
        flood = flood.updateMask(known.And(both))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    flood = flood.rename('flood')
    receipt = rio.save_raster(flood, 'flood')
    out = {'status': res['status'], 'n': n, 'sum_d': sum_d if n else 0, 'sum_d2': sum_d2 if n else 0,
           'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
           'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
