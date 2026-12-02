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
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    geom = ee.Geometry.Rectangle(
        [left, top - cfg['height'] * 10, left + cfg['width'] * 10, top],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    d = post.subtract(pre).updateMask(county).rename('D')
    stat_img = ee.Image.cat([d.rename('n'), d.rename('s'), d.pow(2).rename('s2')])
    red = (ee.Reducer.count().unweighted().forEachBand(stat_img.select('n'))
           .combine(ee.Reducer.sum().unweighted().forEachBand(stat_img.select(['s', 's2'])), sharedInputs=False))
    r = stat_img.reduceRegion(reducer=red, geometry=geom, crs=cfg['crs'],
                              crsTransform=cfg['window_transform'],
                              maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
    n = int(r.get('n') or 0)
    s = float(r.get('s') or 0.0)
    s2 = float(r.get('s2') or 0.0)
    if n == 0:
        s = 0
        s2 = 0
    res = cd_threshold(n, s, s2, cfg['k'])
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if res['status'] == 'OK':
        flood = d.lt(res['threshold']).And(permanent.Not()).updateMask(known)
        flood = flood.where(permanent.And(d.mask()), 0).updateMask(known.And(d.mask()))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': res['status'], 'n': n, 'sum_d': s, 'sum_d2': s2,
              'mean': res['mean'], 'std': res['std'], 'threshold': res['threshold'],
              'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
