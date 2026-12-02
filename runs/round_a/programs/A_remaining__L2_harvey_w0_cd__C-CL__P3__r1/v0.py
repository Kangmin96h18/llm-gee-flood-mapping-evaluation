import json
import math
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


def region(cfg):
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    w, h = cfg['width'], cfg['height']
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    both = pre.mask().And(post.mask()).And(county.mask())
    d = post.subtract(pre).updateMask(both).updateMask(county)
    stat_img = ee.Image.cat(d.rename('d'), d.multiply(d).rename('d2'))
    reducer = (ee.Reducer.count().unweighted()
               .combine(ee.Reducer.sum().unweighted(), sharedInputs=False))
    # count and sums need per-band handling: use separate reductions in one call
    img3 = ee.Image.cat(d.rename('d'), d.rename('s1'), d.multiply(d).rename('s2'))
    red = (ee.Reducer.count().unweighted().forEachBand(img3.select(['d']))
           .combine(ee.Reducer.sum().unweighted().forEachBand(img3.select(['s1', 's2'])),
                    sharedInputs=False))
    res = img3.reduceRegion(reducer=red, geometry=region(cfg), crs=cfg['crs'],
                            crsTransform=cfg['window_transform'], maxPixels=100000000,
                            tileScale=4, bestEffort=False).getInfo()
    n = int(res.get('d_count', res.get('d')) or 0) if res else 0
    s1 = float(res.get('s1_sum', res.get('s1')) or 0) if res else 0.0
    s2 = float(res.get('s2_sum', res.get('s2')) or 0) if res else 0.0
    if n == 0:
        s1, s2 = 0, 0
    out = cd_threshold(n, s1, s2, cfg['k'])

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if out['status'] == 'OK':
        flood = d.lt(out['threshold']).And(permanent.Not())
        flood = flood.where(permanent, 0)
        flood = flood.updateMask(known).updateMask(d.mask())
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))
    flood = flood.unmask(0, False) if False else flood
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': out['status'], 'n': n, 'sum_d': s1 if n else 0,
              'sum_d2': s2 if n else 0, 'mean': out['mean'], 'std': out['std'],
              'threshold': out['threshold'], 'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
