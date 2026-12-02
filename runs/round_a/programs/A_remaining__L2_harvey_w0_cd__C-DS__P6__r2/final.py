"""L2 change detection: threshold = mean(D) - k * population std(D)."""

import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


# ---------------------------------------------------------------------------
# Pure function (no GEE, no I/O)
# ---------------------------------------------------------------------------
def cd_threshold(n, sum_d, sum_d2, k):
    """Return {'status', 'mean', 'std', 'threshold'} from reduction aggregates.

    n       : integer count of statistics-domain pixels (n >= 0)
    sum_d   : finite sum of the differences D = post - pre (dB)
    sum_d2  : finite sum of D squared
    k       : finite standard-deviation multiplier (k >= 0)
    """
    n = int(n)
    if n <= 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'mean': None,
            'std': None,
            'threshold': None,
        }
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {
        'status': 'OK',
        'mean': mean,
        'std': std,
        'threshold': threshold,
    }


# ---------------------------------------------------------------------------
# Helpers for the frozen grid
# ---------------------------------------------------------------------------
def window_geometry(cfg):
    tr = cfg['window_transform']
    width, height = cfg['width'], cfg['height']
    x_left = tr[2]
    y_top = tr[5]
    x_right = tr[2] + tr[0] * width
    y_bottom = tr[5] + tr[4] * height
    x_min, x_max = min(x_left, x_right), max(x_left, x_right)
    y_min, y_max = min(y_bottom, y_top), max(y_bottom, y_top)
    return ee.Geometry.Rectangle([x_min, y_min, x_max, y_max],
                                 proj=ee.Projection(cfg['crs']),
                                 geodesic=False)


def reduction_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': cfg['max_pixels'],
        'tileScale': cfg['tile_scale'],
        'bestEffort': False,
    }


def load_vv(image_id):
    return ee.Image(image_id).select('VV').toDouble()


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    k = float(cfg['k'])

    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    pre = load_vv(cfg['pre_id'])
    post = load_vv(cfg['post_id'])

    # Statistics / classification domain: county AND both observations present.
    diff = post.subtract(pre).toDouble().updateMask(county)
    domain_mask = diff.mask()

    stats_img = ee.Image.cat([
        diff.rename('d'),
        diff.multiply(diff).rename('d2'),
    ])
    reducer = ee.Reducer.sum().unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True)
    raw = stats_img.reduceRegion(
        reducer=reducer, **reduction_args(cfg, window_geometry(cfg))).getInfo() or {}

    n = int(raw.get('d_count') or 0)
    sum_d = float(raw.get('d_sum') or 0.0)
    sum_d2 = float(raw.get('d2_sum') or 0.0)

    cd = cd_threshold(n, sum_d, sum_d2, k)

    # JRC masks (preserve the three-way distinction).
    wc_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    obs_known = wc.mask().Not().And(obs.gt(0)).unmask(0)
    known = wc_known.Or(obs_known).unmask(0)
    permanent = wc.eq(3).unmask(0)

    if cd['status'] == 'OK' and n > 0:
        threshold = cd['threshold']
        binary = diff.lt(threshold)
        flood = binary.where(permanent, 0)
        flood_mask = domain_mask.And(known)
        flood = flood.updateMask(flood_mask).toByte().rename('flood')
    else:
        # Entirely masked county image.
        flood = ee.Image.constant(0).toByte().rename('flood').updateMask(
            ee.Image.constant(0).eq(1))

    receipt = rio.save_raster(flood, 'flood')

    if cd['status'] == 'OK' and n > 0:
        result = {
            'status': 'OK',
            'n': n,
            'sum_d': sum_d,
            'sum_d2': sum_d2,
            'mean': cd['mean'],
            'std': cd['std'],
            'threshold': cd['threshold'],
            'outputs': {'flood': receipt},
        }
    else:
        result = {
            'status': 'NO_VALID_PIXELS',
            'n': 0,
            'sum_d': 0,
            'sum_d2': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'outputs': {'flood': receipt},
        }

    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')
    print('DONE', cfg.get('task_id'), result['status'], result['n'])


if __name__ == '__main__':
    main()
