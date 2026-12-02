"""L2 change detection: flood = D < mean(D) - k * population_std(D).

Pure threshold function at module top level; main flow only under __main__.
Statistics: one reduceRegion (count + sums, unweighted) over the frozen window
grid on county AND pre-valid AND post-valid pixels; no JRC restriction there.
Classification: county pixels; masked if either VV missing or JRC unknown;
permanent water (waterClass==3) -> 0; otherwise 1 iff D < T (strict).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure mean-minus-k*sigma threshold from aggregate statistics.

    Arguments: integer n >= 0, finite sums of D and D*D, finite k >= 0.
    Returns dict with exactly status, mean, std, threshold. For n == 0 the
    status is NO_VALID_PIXELS and the three numbers are None. Population
    variance (divide by n, no sample correction); no clipping of the result.
    Does not call GEE or perform any I/O.
    """
    n = int(n)
    if n <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = float(sum_d) / float(n)
    var = float(sum_d2) / float(n) - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {'status': 'OK', 'mean': mean, 'std': std, 'threshold': threshold}


def window_region(cfg):
    """Axis-aligned full-window rectangle built from the frozen affine grid."""
    tr = cfg['window_transform']
    x0 = tr[2]
    y1 = tr[5]
    x1 = x0 + tr[0] * cfg['width']
    y0 = y1 + tr[4] * cfg['height']
    return ee.Geometry.Rectangle([x0, y0, x1, y1],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def reduction_args(cfg, geometry):
    """Prescribed reduceRegion parameters; scale is never passed."""
    return {'geometry': geometry, 'crs': cfg['crs'],
            'crsTransform': cfg['window_transform'],
            'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
            'bestEffort': False}


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    # VV only, already dB; preserve each scene's observation mask; double.
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()
    d = post.subtract(pre)                      # mask: pre-valid AND post-valid
    d_stats = d.updateMask(county)              # statistics domain: county AND both valid

    # One reduceRegion call: unweighted count + sum(D) + sum(D*D).
    reducer = (ee.Reducer.count()
               .combine(ee.Reducer.sum(), 'd_', True)
               .combine(ee.Reducer.sum(), 'd2_', True)).unweighted()
    bands = ee.Image.cat([d_stats.rename('d'),
                          d_stats.multiply(d_stats).rename('d2')])
    stats = bands.reduceRegion(reducer=reducer,
                               **reduction_args(cfg, window_region(cfg))).getInfo()

    n = int(stats.get('d_count') or 0)
    sum_d = float(stats.get('d_d_sum') or 0.0)
    sum_d2 = float(stats.get('d2_d2_sum') or 0.0)

    res = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))

    if res['status'] == 'OK':
        # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
        known = ((wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))).unmask(0)
                 .Or((wc.mask().Not().And(obs.gt(0))).unmask(0)))
        permanent = wc.eq(3).unmask(0)
        domain = county.mask().And(d.mask()).And(known.gt(0))
        is_flood = d.lt(res['threshold']).unmask(0).And(permanent.eq(1).Not())
        value = ee.Image.constant(0).where(is_flood, 1).rename('flood')
        flood = value.updateMask(domain)
    else:
        n = 0
        sum_d = 0
        sum_d2 = 0
        # Entirely masked county image when there are no valid pixels.
        flood = (ee.Image.constant(0).rename('flood')
                 .updateMask(ee.Image.constant(0)))

    receipt = rio.save_raster(flood, 'flood')

    result = {
        'status': res['status'],
        'n': int(n),
        'sum_d': sum_d,
        'sum_d2': sum_d2,
        'mean': res['mean'],
        'std': res['std'],
        'threshold': res['threshold'],
        'outputs': {'flood': receipt},
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')
    print('DONE', result['status'], result['n'], result['threshold'])


if __name__ == '__main__':
    main()
