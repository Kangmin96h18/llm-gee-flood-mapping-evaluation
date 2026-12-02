import json
import math
from pathlib import Path

import ee


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold helper.

    Accepts an integer pixel count n>=0, finite sums and a finite k>=0.
    Returns a dict with exactly: status, mean, std, threshold.
    """
    n = int(n)
    if n <= 0:
        return {
            'status': 'NO_VALID_PIXELS',
            'mean': None,
            'std': None,
            'threshold': None,
        }
    mean = float(sum_d) / float(n)
    var = float(sum_d2) / float(n) - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {
        'status': 'OK',
        'mean': mean,
        'std': std,
        'threshold': threshold,
    }


def window_region(cfg):
    tr = [float(v) for v in cfg['window_transform']]
    a, b, c, d, e, f = tr
    width = float(cfg['width'])
    height = float(cfg['height'])
    xmin = c
    xmax = c + a * width
    ymax = f
    ymin = f + e * height
    coords = [xmin, ymin, xmax, ymax]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg['crs']),
                                 geodesic=False)


def reduction_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg['max_pixels']),
        'tileScale': int(cfg['tile_scale']),
        'bestEffort': False,
    }


def _pick(info, band, stat):
    key = '{}_{}'.format(band, stat)
    if key in info:
        return info[key]
    for k, v in info.items():
        parts = k.split('_')
        if len(parts) >= 2 and parts[0] == band and parts[-1] == stat:
            return v
    return None


def main():
    import runner_io_main as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']

    pre = (ee.Image(cfg['pre_id']).select('VV').updateMask(county).toDouble())
    post = (ee.Image(cfg['post_id']).select('VV').updateMask(county).toDouble())

    d = post.subtract(pre).rename('d')
    d2 = d.multiply(d).rename('d2')
    stacked = ee.Image.cat([d, d2])

    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    info = stacked.reduceRegion(reducer=reducer,
                                **reduction_args(cfg, window_region(cfg))).getInfo()

    raw_n = _pick(info, 'd', 'count')
    n = int(raw_n) if raw_n is not None else 0
    raw_sum = _pick(info, 'd', 'sum')
    raw_sum2 = _pick(info, 'd2', 'sum')
    if n <= 0:
        sum_d = 0
        sum_d2 = 0
        n = 0
    else:
        sum_d = float(raw_sum) if raw_sum is not None else 0.0
        sum_d2 = float(raw_sum2) if raw_sum2 is not None else 0.0

    stats = cd_threshold(n, sum_d, sum_d2, cfg['k'])

    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    wc_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    masked_no_obs = wc.mask().Not().And(obs.gt(0).unmask(0))
    known = wc_known.Or(masked_no_obs).unmask(0).gt(0)
    permanent = wc.eq(3).unmask(0).gt(0)

    domain = (pre.mask().unmask(0).gt(0)
              .And(post.mask().unmask(0).gt(0))
              .And(known))

    if n > 0:
        threshold = float(stats['threshold'])
        flood = d.lt(threshold).where(permanent, 0).updateMask(domain).toUint8()
    else:
        flood = ee.Image.constant(0).toUint8().updateMask(ee.Image.constant(0))
    flood = flood.rename('flood')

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
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')
    print('DONE', result['status'], result['n'])


if __name__ == '__main__':
    main()
