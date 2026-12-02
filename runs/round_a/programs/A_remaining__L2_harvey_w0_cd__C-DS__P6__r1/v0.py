import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


# ---------------------------------------------------------------------------
# Pure function (no GEE, no file / network I/O)
# ---------------------------------------------------------------------------
def cd_threshold(n, sum_d, sum_d2, k):
    """Mean minus k population standard deviations of D = post - pre.

    Returns exactly status, mean, std, threshold.
    n == 0  -> NO_VALID_PIXELS with three null numbers.
    """
    n = int(n)
    k = float(k)
    if n <= 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'mean': None,
            'std': None,
            'threshold': None,
        }
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    mean = sum_d / n
    var = sum_d2 / n - mean * mean
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - k * std
    return {
        'status': 'OK',
        'mean': mean,
        'std': std,
        'threshold': threshold,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def window_region(cfg, row=0, col=0, width=None, height=None):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    a, b, c, d, e, f = [float(v) for v in cfg['window_transform']]
    width = int(cfg['width']) if width is None else int(width)
    height = int(cfg['height']) if height is None else int(height)
    x_left = c + a * col + b * row
    y_top = f + d * col + e * row
    x_right = x_left + a * width
    y_bottom = y_top + e * height
    coords = [
        min(x_left, x_right), min(y_top, y_bottom),
        max(x_left, x_right), max(y_top, y_bottom),
    ]
    return ee.Geometry.Rectangle(
        coords, proj=ee.Projection(cfg['crs']), geodesic=False)


def pick_value(result, band, stat):
    """Look up a reducer output value defensively (band/stat naming)."""
    if not result:
        return None
    key = band + '_' + stat
    if key in result and result[key] is not None:
        return result[key]
    for name, value in result.items():
        if value is None:
            continue
        if name.startswith(band + '_') and name.endswith(stat):
            return value
    for name, value in result.items():
        if value is None:
            continue
        parts = name.split('_')
        if parts[0] == band and stat in parts[1:]:
            return value
    return None


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    window_transform = [float(v) for v in cfg['window_transform']]
    width = int(cfg['width'])
    height = int(cfg['height'])
    offsets = cfg.get('window_offsets_in_parent', {'row': 0, 'col': 0})
    _ = offsets
    pre_id = cfg['pre_id']
    post_id = cfg['post_id']
    histogram = cfg.get('histogram', {})
    threshold_range = cfg.get('threshold_range', [-30, -5])
    _ = (histogram, threshold_range)
    max_pixels = int(cfg.get('max_pixels', 100000000))
    tile_scale = int(cfg.get('tile_scale', 4))
    k = float(cfg['k'])

    # VV in dB, original observation masks preserved, county applied.
    pre = ee.Image(pre_id).select('VV').toDouble().updateMask(county)
    post = ee.Image(post_id).select('VV').toDouble().updateMask(county)

    diff = post.subtract(pre).rename('d')
    diff_sq = diff.multiply(diff).rename('d2')
    stack = ee.Image.cat([diff, diff_sq])

    geometry = window_region(cfg, width=width, height=height)
    reducer = ee.Reducer.count().unweighted().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True)

    raw = stack.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=crs,
        crsTransform=window_transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo() or {}

    n_raw = pick_value(raw, 'd', 'count')
    n = int(n_raw) if n_raw is not None else 0
    if n > 0:
        sum_d = float(pick_value(raw, 'd', 'sum') or 0.0)
        sum_d2 = float(pick_value(raw, 'd2', 'sum') or 0.0)
    else:
        n = 0
        sum_d = 0
        sum_d2 = 0

    stats = cd_threshold(n, sum_d, sum_d2, k)

    # JRC masks (raw assets, distinctions preserved).
    known = (
        wc.eq(1).unmask(0)
        .Or(wc.eq(2).unmask(0))
        .Or(wc.eq(3).unmask(0))
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    ).gt(0)
    permanent = wc.eq(3).unmask(0).gt(0)

    if stats['status'] == 'OK':
        threshold = float(stats['threshold'])
        flood = diff.lt(threshold).where(permanent, ee.Image(0))
        flood = flood.updateMask(diff.mask().And(known))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {'flood': rio.save_raster(flood, 'flood')}

    result = {
        'status': stats['status'],
        'n': int(n),
        'sum_d': sum_d,
        'sum_d2': sum_d2,
        'mean': stats['mean'],
        'std': stats['std'],
        'threshold': stats['threshold'],
        'outputs': outputs,
    }
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')
    print('CD_DONE', cfg.get('task_id'), result['status'], result['n'])


if __name__ == '__main__':
    main()
