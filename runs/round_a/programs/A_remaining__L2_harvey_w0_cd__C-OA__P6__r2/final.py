import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {'status': 'OK', 'mean': mean, 'std': std,
            'threshold': mean - float(k) * std}


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    difference = post.subtract(pre).rename('d').updateMask(county)
    squared = difference.multiply(difference).rename('d2')
    a, b, c, d, e, f = cfg['window_transform']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in [(0, 0), (cfg['width'], 0),
                                (0, cfg['height']), (cfg['width'], cfg['height'])]]
    region = ee.Geometry.Rectangle(
        [min(p[0] for p in corners), min(p[1] for p in corners),
         max(p[0] for p in corners), max(p[1] for p in corners)],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(), sharedInputs=True)
    stats = difference.addBands(squared).reduceRegion(
        reducer=reducer, geometry=region, crs=cfg['crs'],
        crsTransform=cfg['window_transform'], maxPixels=cfg['max_pixels'],
        tileScale=cfg['tile_scale'], bestEffort=False).getInfo()
    n = int(stats.get('d_count') or 0)
    sum_d = float(stats.get('d_sum') or 0) if n else 0
    sum_d2 = float(stats.get('d2_sum') or 0) if n else 0
    analysis = cd_threshold(n, sum_d, sum_d2, cfg['k'])
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    known_classes = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    observed_masked = wc.mask().Not().And(obs.gt(0).unmask(0, False)).unmask(0, False)
    known = known_classes.Or(observed_masked)
    permanent = wc.eq(3).unmask(0, False)
    if analysis['status'] == 'OK':
        flood = difference.lt(analysis['threshold']).And(permanent.Not()).updateMask(known)
    else:
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    flood = flood.rename('flood').toUint8()
    receipt = rio.save_raster(flood, 'flood')
    result = {'status': analysis['status'], 'n': n, 'sum_d': sum_d,
              'sum_d2': sum_d2, 'mean': analysis['mean'], 'std': analysis['std'],
              'threshold': analysis['threshold'], 'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
