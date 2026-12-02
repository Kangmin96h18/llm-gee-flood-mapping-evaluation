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
    w, h = int(cfg['width']), int(cfg['height'])
    left, top = tr[2], tr[5]
    return ee.Geometry.Rectangle(
        [left, top + h * tr[4], left + w * tr[0], top],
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
    d = post.subtract(pre).toDouble()
    d2 = d.multiply(d).toDouble()

    stats_img = ee.Image.cat(
        d.multiply(0).add(1).rename('n'),
        d.rename('sum_d'),
        d2.rename('sum_d2'),
    )
    raw = stats_img.reduceRegion(
        reducer=ee.Reducer.sum().unweighted(),
        **reduction_args(cfg, region(cfg)),
    ).getInfo()

    n = int(raw.get('n') or 0)
    if n <= 0:
        n = 0
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(raw.get('sum_d') or 0.0)
        sum_d2 = float(raw.get('sum_d2') or 0.0)

    cd_res = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if cd_res['status'] == 'OK' and cd_res['threshold'] is not None:
        flood = d.lt(cd_res['threshold']).And(permanent.Not()).updateMask(known)
    else:
        flood = d.multiply(0).updateMask(ee.Image(0))

    flood_receipt = rio.save_raster(flood, 'flood')
    if flood_receipt.get('status') != 'completed':
        raise RuntimeError(f"Export failed: {flood_receipt}")
    outputs = {'flood': flood_receipt}

    result = {
        'status': cd_res['status'],
        'n': int(n),
        'sum_d': 0 if n == 0 else float(sum_d),
        'sum_d2': 0 if n == 0 else float(sum_d2),
        'mean': cd_res['mean'],
        'std': cd_res['std'],
        'threshold': cd_res['threshold'],
        'outputs': outputs,
    }
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
