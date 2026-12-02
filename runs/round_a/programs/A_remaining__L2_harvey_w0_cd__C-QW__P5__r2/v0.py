"""L2 change detection: flood = (post VV - pre VV) < mean - k * population std.

Pure function ``cd_threshold`` computes the statistics from GEE reduction results.
The main flow reads task.json, uses runner_io_main for inputs/exports, and writes
result.json.  Importing this module performs no GEE initialisation and no I/O.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


# --------------------------------------------------------------------------
# Pure function (no GEE calls, no file/network I/O)
# --------------------------------------------------------------------------
def cd_threshold(n, sum_d, sum_d2, k):
    """Change-detection threshold: mean(D) - k * population_std(D).

    Parameters
    ----------
    n : int
        Number of valid difference pixels (>= 0).
    sum_d : float
        Sum of D over those pixels (finite).
    sum_d2 : float
        Sum of D*D over those pixels (finite, double precision).
    k : float
        Non-negative multiplier of the population standard deviation.

    Returns
    -------
    dict with exactly the keys ``status``, ``mean``, ``std``, ``threshold``.
    ``status`` is ``'OK'`` with numbers when n > 0, otherwise
    ``'NO_VALID_PIXELS'`` with the three numbers set to ``None``.
    """
    try:
        n_int = int(n)
    except (TypeError, ValueError):
        n_int = 0

    if n_int <= 0:
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None,
                'threshold': None}

    try:
        total_d = float(sum_d)
        total_d2 = float(sum_d2)
        k_val = float(k)
    except (TypeError, ValueError):
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None,
                'threshold': None}

    mean = total_d / n_int
    var = total_d2 / n_int - mean * mean
    if not math.isfinite(var):
        var = 0.0
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - k_val * std

    if not (math.isfinite(mean) and math.isfinite(std)
            and math.isfinite(threshold)):
        return {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None,
                'threshold': None}

    return {'status': 'OK', 'mean': float(mean), 'std': float(std),
            'threshold': float(threshold)}


# --------------------------------------------------------------------------
# Helpers (all of them touch Earth Engine, so they run only inside main())
# --------------------------------------------------------------------------
def window_geometry(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = [float(v) for v in cfg['window_transform']]
    a, b, c, d, e, f = tr[0], tr[1], tr[2], tr[3], tr[4], tr[5]
    width = int(cfg['width'])
    height = int(cfg['height'])
    x0 = c
    y0 = f
    x1 = c + a * width + b * height
    y1 = f + d * width + e * height
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg['crs']),
                                 geodesic=False)


def reduction_args(cfg, geometry):
    """Prescribed reduceRegion keyword arguments (no ``scale``)."""
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg.get('max_pixels', 100000000)),
        'tileScale': int(cfg.get('tile_scale', 4)),
        'bestEffort': False,
    }


def _stat_value(stats, preferred, fallbacks, default):
    for key in (preferred,) + tuple(fallbacks):
        if key in stats and stats[key] is not None:
            return stats[key]
    return default


def _finite_float(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def jrc_masks(inputs):
    """Return (known, permanent) 0/1 unmasked images from the JRC inputs."""
    waterclass = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']

    explicit = (waterclass.eq(1)
                .Or(waterclass.eq(2))
                .Or(waterclass.eq(3))
                .unmask(0))
    masked_with_obs = (waterclass.mask().Not()
                       .And(valid_obs.gt(0).unmask(0)))
    known = explicit.Or(masked_with_obs.unmask(0))
    permanent = waterclass.eq(3).unmask(0)
    return known, permanent


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    # Must be the very first Earth Engine interaction.
    inputs = rio.get_inputs()

    county = inputs['county_mask']
    known, permanent = jrc_masks(inputs)

    # VV only, already dB, observation masks preserved, county applied.
    pre = (ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county))
    post = (ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county))
    diff = post.subtract(pre)

    geometry = window_geometry(cfg)
    rargs = reduction_args(cfg, geometry)

    # One reduceRegion for n, sum(D) and sum(D*D); domain = county & pre & post.
    stats_image = diff.rename('d').addBands(diff.multiply(diff).rename('d2'))
    reducer = ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True)
    raw = stats_image.reduceRegion(reducer=reducer, **rargs).getInfo() or {}

    n = int(round(float(_stat_value(raw, 'd_count', ('d2_count', 'count'), 0))))
    sum_d = _finite_float(_stat_value(raw, 'd_sum', ('sum',), 0.0), 0.0)
    sum_d2 = _finite_float(_stat_value(raw, 'd2_sum', ('d2_sum',), 0.0), 0.0)

    k = float(cfg.get('k', 1.5))
    computed = cd_threshold(n, sum_d, sum_d2, k)
    status = computed['status']
    mean = computed['mean']
    std = computed['std']
    threshold = computed['threshold']

    # Pixel classification over the supplied county grid.
    if status == 'OK':
        classified = diff.lt(threshold).And(permanent.Not())
    else:
        classified = diff.multiply(0).updateMask(ee.Image.constant(0))
    flood = classified.updateMask(known).rename('flood')

    receipt = rio.save_raster(flood, 'flood')
    outputs = {'flood': receipt}

    if status == 'OK':
        receipt_status = receipt.get('status') if isinstance(receipt, dict) else None
        if receipt_status != 'completed':
            status = 'EXPORT_FAILED'

    result = {
        'status': status,
        'n': int(n),
        'sum_d': float(sum_d) if n > 0 else 0,
        'sum_d2': float(sum_d2) if n > 0 else 0,
        'mean': mean,
        'std': std,
        'threshold': threshold,
        'outputs': outputs,
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding='utf-8')
    print('L2_CD_DONE', status, result['n'], result['threshold'])


if __name__ == '__main__':
    main()
