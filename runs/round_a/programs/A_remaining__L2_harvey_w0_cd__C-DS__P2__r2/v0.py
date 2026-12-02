import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold calculation.

    Returns (status, mean, std, threshold).
    """
    n = int(n)
    if n > 0:
        mean = float(sum_d) / n
        variance = float(sum_d2) / n - mean * mean
        if variance < 0.0:
            variance = 0.0
        std = math.sqrt(variance)
        threshold = mean - float(k) * std
        return 'OK', mean, std, threshold
    return 'NO_VALID_PIXELS', None, None, None


def _window_rectangle(cfg):
    a, b, c, d, e, f = [float(v) for v in cfg['window_transform']]
    width = int(cfg['width'])
    height = int(cfg['height'])

    left = c
    top = f
    right = c + width * a + height * b
    bottom = f + width * d + height * e

    coords = [left, bottom, right, top]
    return ee.Geometry.Rectangle(
        coords,
        proj=ee.Projection(cfg['crs']),
        geodesic=False,
    )


def _info_value(info, band, stat):
    for key in (band + '_' + stat, stat + '_' + band):
        if key in info:
            return info[key]
    for key, value in info.items():
        if band in key and stat in key:
            return value
    return None


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    inputs = rio.get_inputs()
    county = inputs['county_mask']
    waterclass = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']

    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()

    both_valid = pre.mask().And(post.mask())
    difference = post.subtract(pre).updateMask(both_valid)

    stats_image = ee.Image.cat([
        difference.rename('D'),
        difference.multiply(difference).rename('D2'),
    ]).updateMask(county)

    geometry = _window_rectangle(cfg)
    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum(),
        sharedInputs=True,
    )

    stats = stats_image.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=cfg['crs'],
        crsTransform=cfg['window_transform'],
        maxPixels=int(cfg.get('max_pixels', 100000000)),
        tileScale=float(cfg.get('tile_scale', 4)),
        bestEffort=False,
    ).getInfo()

    n_raw = _info_value(stats, 'D', 'count')
    sum_d_raw = _info_value(stats, 'D', 'sum')
    sum_d2_raw = _info_value(stats, 'D2', 'sum')

    n = int(n_raw) if n_raw is not None else 0
    if n > 0:
        sum_d = float(sum_d_raw) if sum_d_raw is not None else 0.0
        sum_d2 = float(sum_d2_raw) if sum_d2_raw is not None else 0.0
    else:
        sum_d = 0
        sum_d2 = 0

    k = float(cfg.get('k', 1.5))
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    wc_known_direct = (
        waterclass.eq(1)
        .Or(waterclass.eq(2))
        .Or(waterclass.eq(3))
    )
    wc_masked = waterclass.mask().Not()
    known = (
        wc_known_direct.unmask(0)
        .Or(wc_masked.And(valid_obs.gt(0)).unmask(0))
    )
    known_mask = known.eq(1)

    permanent = waterclass.eq(3).unmask(0)
    county_inside = county.unmask(0).eq(1)

    classified_mask = both_valid.And(known_mask).And(county_inside)

    if status == 'OK':
        flood_values = (
            difference.lt(threshold)
            .And(permanent.Not())
            .unmask(0)
        )
        flood = (
            flood_values
            .updateMask(classified_mask)
            .toByte()
            .rename('flood')
        )
    else:
        flood = (
            ee.Image.constant(0)
            .updateMask(ee.Image(0))
            .toByte()
            .rename('flood')
        )

    outputs = {
        'flood': rio.save_raster(flood, 'flood'),
    }

    result = {
        'status': status,
        'n': n,
        'sum_d': sum_d,
        'sum_d2': sum_d2,
        'mean': mean,
        'std': std,
        'threshold': threshold,
        'outputs': outputs,
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False),
        encoding='utf-8',
    )
    print('DONE', status, n)


if __name__ == '__main__':
    main()
