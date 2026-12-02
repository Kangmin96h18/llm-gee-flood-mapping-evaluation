"""L2 change detection (CD): threshold = mean(D) - k * population_std(D), D = post VV - pre VV (dB).

Pure function cd_threshold(n, sum_d, sum_d2, k) is module-level, side-effect free and
drives both result.json and the flood classification. Main flow is behind __main__.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Population mean/std of the difference D and the CD threshold mean - k*std.

    Pure: no Earth Engine calls, no file/network I/O.
    Accepts integer n >= 0, finite sums and finite k >= 0.
    Returns exactly {'status', 'mean', 'std', 'threshold'}; for n == 0 the status is
    NO_VALID_PIXELS and the three numbers are None. No sample correction, no clipping.
    """
    n_int = int(n)
    if n_int <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    mean = float(sum_d) / float(n_int)
    var = float(sum_d2) / float(n_int) - mean * mean
    std = math.sqrt(var if var > 0.0 else 0.0)
    threshold = mean - float(k) * std
    return {'status': 'OK', 'mean': float(mean), 'std': float(std), 'threshold': float(threshold)}


def window_region(cfg):
    """Axis-aligned rectangle of the whole frozen window, built from the affine grid."""
    tr = cfg['window_transform']
    width = int(cfg['width'])
    height = int(cfg['height'])
    left = tr[2]
    top = tr[5]
    coords = [left, top + tr[4] * height, left + tr[0] * width, top]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg['crs']), geodesic=False)


def reduction_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg.get('max_pixels', 100000000)),
        'tileScale': int(cfg.get('tile_scale', 4)),
        'bestEffort': False,
    }


def _stat(raw, names, default):
    for name in names:
        if name in raw and raw[name] is not None:
            return raw[name]
    return default


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']

    # Only VV (already dB); preserve the native observation masks, no filtering.
    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()

    # Statistics domain: county AND pre-valid AND post-valid (no JRC condition).
    d = post.subtract(pre).rename('d').updateMask(county)
    stats_image = d.addBands(d.multiply(d).rename('d2'))

    reducer = (ee.Reducer.count().unweighted()
               .combine(ee.Reducer.sum().unweighted(), sharedInputs=True))
    raw = stats_image.reduceRegion(
        reducer=reducer, **reduction_args(cfg, window_region(cfg))).getInfo() or {}

    n = int(_stat(raw, ('d_count', 'd2_count', 'count', 'n'), 0) or 0)
    if n > 0:
        sum_d = float(_stat(raw, ('d_sum', 'sum_d', 'd'), 0.0) or 0.0)
        sum_d2 = float(_stat(raw, ('d2_sum', 'sum_d2', 'd2'), 0.0) or 0.0)
    else:
        n = 0
        sum_d = 0.0
        sum_d2 = 0.0

    computed = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))
    status = computed['status']

    # JRC known / permanent water, keeping the 0 / masked distinctions.
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    if status == 'OK':
        flood = (d.lt(computed['threshold'])
                 .And(permanent.Not())
                 .updateMask(known)
                 .rename('flood'))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')

    outputs = {'flood': rio.save_raster(flood, 'flood')}

    result = {
        'status': status,
        'n': int(n),
        'sum_d': float(sum_d),
        'sum_d2': float(sum_d2),
        'mean': computed['mean'],
        'std': computed['std'],
        'threshold': computed['threshold'],
        'outputs': outputs,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', result['status'], result['n'], result['threshold'])


if __name__ == '__main__':
    main()
