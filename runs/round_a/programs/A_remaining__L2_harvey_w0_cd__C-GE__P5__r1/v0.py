import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k=1.5):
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


def window_geometry(cfg):
    tr = cfg['window_transform']
    w = cfg['width']
    h = cfg['height']
    left = tr[2]
    top = tr[5]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg['crs']),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()

    d = post.subtract(pre).toDouble().updateMask(county).rename('d')
    d2 = d.multiply(d).toDouble().rename('d2')

    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    )
    raw = d.addBands(d2).reduceRegion(
        reducer=reducer,
        geometry=window_geometry(cfg),
        crs=cfg['crs'],
        crsTransform=cfg['window_transform'],
        maxPixels=int(cfg['max_pixels']),
        tileScale=int(cfg['tile_scale']),
        bestEffort=False,
    ).getInfo()

    n = int(raw.get('d_count') or 0)
    sum_d = float(raw['d_sum']) if n > 0 else 0
    sum_d2 = float(raw['d2_sum']) if n > 0 else 0

    stats = cd_threshold(n, sum_d, sum_d2, float(cfg['k']))

    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if stats['status'] == 'OK' and stats['threshold'] is not None:
        flood = (
            d.lt(stats['threshold'])
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
            .rename('flood')
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')

    flood_receipt = rio.save_raster(flood, 'flood')
    outputs = {'flood': flood_receipt}

    result = {
        'status': stats['status'],
        'n': n,
        'sum_d': sum_d,
        'sum_d2': sum_d2,
        'mean': stats['mean'],
        'std': stats['std'],
        'threshold': stats['threshold'],
        'outputs': outputs,
    }
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
