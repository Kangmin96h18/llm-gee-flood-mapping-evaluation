import json, math
from pathlib import Path
import ee
import runner_io_main as rio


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
    d = post.subtract(pre).updateMask(county)
    tr = cfg['window_transform']
    w, h = cfg['width'], cfg['height']
    geom = ee.Geometry.Rectangle([tr[2], tr[5] - h * 10, tr[2] + w * 10, tr[5]],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)
    stack = ee.Image.cat(d.multiply(0).add(1).rename('n'), d.rename('d'),
                         d.multiply(d).rename('d2'))
    s = stack.reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=geom,
                           crs=cfg['crs'], crsTransform=tr, maxPixels=100000000,
                           tileScale=4, bestEffort=False).getInfo()
    n = int(round(s.get('n') or 0))
    sum_d = float(s.get('d') or 0) if n > 0 else 0
    sum_d2 = float(s.get('d2') or 0) if n > 0 else 0
    res = cd_threshold(n, sum_d, sum_d2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': sum_d, 'sum_d2': sum_d2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
