import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold function (no GEE, no file/network I/O).

    Accepts an integer n >= 0, finite sums sum_d and sum_d2, and a finite
    k >= 0. For n > 0 computes mean = sum_d / n, population variance
    var = sum_d2 / n - mean**2 (no sample correction), std = sqrt(max(var, 0))
    and threshold = mean - k * std. For n == 0 returns NO_VALID_PIXELS with
    null mean/std/threshold. The threshold is not clipped to any search range.
    """
    n = int(n)
    if n <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {'status': 'OK', 'mean': mean, 'std': std, 'threshold': threshold}


def window_region(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    right = left + cfg['width'] * tr[0]
    bottom = top + cfg['height'] * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def reduction_args(cfg, geometry):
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

    # Sentinel-1 VV (already dB), preserve observation masks, no filtering.
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()

    # D = post - pre over county pixels where both observations are unmasked.
    diff = post.subtract(pre).updateMask(county)

    # One reduceRegion call: nonweighted count and sum statistics of D and D*D.
    stats_img = diff.addBands(diff.multiply(diff)).rename(['D', 'D2'])
    reducer = (ee.Reducer.count().unweighted()
               .combine(ee.Reducer.sum().unweighted(), sharedInputs=True))
    stats = stats_img.reduceRegion(reducer=reducer,
                                   **reduction_args(cfg, window_region(cfg))).getInfo()

    n_raw = stats.get('D_count')
    n = int(n_raw) if n_raw is not None else 0
    sd_raw = stats.get('D_sum')
    sum_d = float(sd_raw) if sd_raw is not None else 0.0
    sd2_raw = stats.get('D2_sum')
    sum_d2 = float(sd2_raw) if sd2_raw is not None else 0.0
    if n == 0:
        sum_d = 0.0
        sum_d2 = 0.0

    thr = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    # Permanent water: waterClass == 3.
    permanent = wc.eq(3).unmask(0)

    if thr['status'] == 'OK':
        # Masked where either VV missing or JRC unknown; permanent water -> 0;
        # otherwise 1 iff D < threshold (strict), else 0.
        flood = diff.lt(thr['threshold']).And(permanent.Not()).updateMask(known)
    else:
        # n = 0: entirely masked county image.
        flood = ee.Image.constant(0.0).updateMask(ee.Image.constant(0))

    outputs = {'flood': rio.save_raster(flood, 'flood')}

    result = {
        'status': thr['status'],
        'n': n,
        'sum_d': sum_d,
        'sum_d2': sum_d2,
        'mean': thr['mean'],
        'std': thr['std'],
        'threshold': thr['threshold'],
        'outputs': outputs,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', result['status'], result['n'], result['threshold'])


if __name__ == '__main__':
    main()
