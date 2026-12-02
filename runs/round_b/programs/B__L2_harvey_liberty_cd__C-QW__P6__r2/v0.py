"""L2 change detection: flood = (VV_post - VV_pre) < mean - k * population std.

Reads task.json, uses runner_io_s24.get_inputs()/save_raster(). The pure helper
cd_threshold converts the actual GEE reduction results (n, sum_d, sum_d2) and k
into status/mean/std/threshold; its return value drives the classification and
result.json. No speckle filtering, mosaicking, terrain correction or other
scientific processing: raw dB VV, nearest-neighbour sampling on the frozen grid.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: CD threshold as mean minus k * population standard deviation.

    Accepts an integer count n >= 0, finite double sums sum_d (of D) and
    sum_d2 (of D*D) and a finite k >= 0. For n > 0:
        mean = sum_d / n
        var  = sum_d2 / n - mean**2      (population variance, no sample correction)
        std  = sqrt(max(var, 0))
        threshold = mean - k * std
    Returns exactly {'status', 'mean', 'std', 'threshold'}: 'OK' with numbers for
    n > 0, 'NO_VALID_PIXELS' with the three numbers null for n == 0. The computed
    threshold is not clipped to any histogram search interval.
    No Earth Engine calls and no file/network I/O here.
    """
    if isinstance(n, bool):
        raise TypeError('n must be an integer, not a boolean')
    try:
        n_float = float(n)
    except (TypeError, ValueError):
        raise TypeError('n must be numeric')
    if not math.isfinite(n_float):
        raise ValueError('n must be finite')
    if n_float != math.floor(n_float):
        raise ValueError('n must be an integer')
    n_int = int(n_float)
    if n_int < 0:
        raise ValueError('n must be >= 0')
    try:
        sum_d = float(sum_d)
        sum_d2 = float(sum_d2)
        k = float(k)
    except (TypeError, ValueError):
        raise TypeError('sum_d, sum_d2 and k must be numeric')
    if not math.isfinite(sum_d) or not math.isfinite(sum_d2):
        raise ValueError('sum_d and sum_d2 must be finite')
    if not math.isfinite(k) or k < 0.0:
        raise ValueError('k must be finite and >= 0')
    if n_int == 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = sum_d / n_int
    var = sum_d2 / n_int - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return {'status': 'OK', 'mean': float(mean), 'std': float(std), 'threshold': float(threshold)}


def window_region(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = [float(v) for v in cfg['window_transform']]
    left, top = tr[2], tr[5]
    right = left + tr[0] * float(cfg['width'])
    bottom = top + tr[4] * float(cfg['height'])
    coords = [min(left, right), min(top, bottom), max(left, right), max(top, bottom)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg['crs']), geodesic=False)


def reduction_args(cfg, geometry):
    """Prescribed reduction parameters: explicit crs/crsTransform, no scale."""
    return {'geometry': geometry,
            'crs': cfg['crs'],
            'crsTransform': cfg['window_transform'],
            'maxPixels': int(cfg['max_pixels']),
            'tileScale': int(cfg['tile_scale']),
            'bestEffort': False}


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    # Raw VV (already dB), observation masks preserved, restricted to the county.
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
    post = ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county)
    d = post.subtract(pre)  # masked where either scene is masked or outside county

    # One reduceRegion over the full window: nonweighted count/sum of D and D*D.
    stats_image = d.rename('d').addBands(d.multiply(d).rename('d2'))
    reducer = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(),
                                                      sharedInputs=True)
    raw = stats_image.reduceRegion(reducer=reducer,
                                   **reduction_args(cfg, window_region(cfg))).getInfo() or {}

    def pick(names, default=0.0):
        for key in names:
            value = raw.get(key)
            if value is not None:
                return float(value)
        return default

    n = int(round(pick(['d_count', 'count_d', 'count'])))
    sum_d = pick(['d_sum', 'sum_d'])
    sum_d2 = pick(['d2_sum', 'sum_d2'])
    if n == 0:
        sum_d = 0.0
        sum_d2 = 0.0

    # Pure function on the actual GEE reduction results; its return value is used
    # for both the classification and result.json.
    outcome = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    if outcome['status'] == 'OK':
        # 1 iff D < threshold (strictly), permanent water forced to 0, unknown masked.
        flood = d.lt(outcome['threshold']).And(permanent.Not()).updateMask(known)
    else:
        # n == 0: entirely masked county image.
        flood = county.multiply(0).updateMask(ee.Image(0))

    outputs = {'flood': rio.save_raster(flood, 'flood')}

    result = {'status': outcome['status'],
              'n': int(n),
              'sum_d': float(sum_d),
              'sum_d2': float(sum_d2),
              'mean': outcome['mean'],
              'std': outcome['std'],
              'threshold': outcome['threshold'],
              'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('SOLUTION_DONE', cfg['task_id'], result['status'], result['n'], result['threshold'])


if __name__ == '__main__':
    main()
