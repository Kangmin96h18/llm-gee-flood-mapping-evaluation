import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'mean': None,
            'std': None,
            'threshold': None,
        }
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    k = float(k)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return {
        'status': 'OK',
        'mean': float(mean),
        'std': float(std),
        'threshold': float(threshold),
    }


def region(cfg):
    tr = cfg['window_transform']
    left, top = tr[2], tr[5]
    right = left + cfg['width'] * tr[0]
    bottom = top + cfg['height'] * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg['crs']),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg.get('max_pixels', 100000000)),
        'tileScale': int(cfg.get('tile_scale', 4)),
        'bestEffort': False,
    }


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']

    pre = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
    post = ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county)

    diff = post.subtract(pre)
    diff2 = diff.multiply(diff).toDouble()

    stats_image = ee.Image.cat(diff.rename('d'), diff2.rename('d2'))
    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    )
    raw = stats_image.reduceRegion(
        reducer=reducer,
        **reduction_args(cfg, region(cfg))
    ).getInfo()

    n = int(raw.get('d_count') or 0)
    if n > 0:
        sum_d = float(raw.get('d_sum') or 0.0)
        sum_d2 = float(raw.get('d2_sum') or 0.0)
    else:
        sum_d = 0
        sum_d2 = 0

    cd_res = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))
    status = cd_res['status']
    mean = cd_res['mean']
    std = cd_res['std']
    threshold = cd_res['threshold']

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if status == 'OK' and threshold is not None:
        flood = diff.lt(threshold).And(permanent.Not()).updateMask(known)
    else:
        flood = diff.multiply(0).updateMask(ee.Image(0))

    flood_receipt = rio.save_raster(flood, 'flood')
    outputs = {'flood': flood_receipt}

    result = {
        'status': status,
        'n': int(n),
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


if __name__ == '__main__':
    main()
