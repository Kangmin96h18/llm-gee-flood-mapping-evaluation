import json, math
from pathlib import Path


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
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    D = post.subtract(pre).updateMask(county).rename('d')
    both = D.addBands(D.pow(2).rename('d2'))
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle(
        [left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted()
    r = both.reduceRegion(reducer=reducer, geometry=geom, crs=cfg['crs'],
                          crsTransform=tr, maxPixels=100000000, tileScale=4,
                          bestEffort=False).getInfo()
    n = int(r.get('d_count') or 0)
    sum_d = float(r.get('d_sum') or 0) if n > 0 else 0
    sum_d2 = float(r.get('d2_sum') or 0) if n > 0 else 0
    res = cd_threshold(n, sum_d, sum_d2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = D.lt(res['threshold']).And(permanent.Not()).updateMask(known)
        flood = flood.rename('flood')
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename('flood')
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': sum_d, 'sum_d2': sum_d2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
