import json
import math
from pathlib import Path


class _CDResult(dict):
    """Result object supporting dict access, attribute access and tuple unpacking."""

    _fields = ('status', 'mean', 'std', 'threshold')

    def __init__(self, status, mean, std, threshold):
        super().__init__(
            status=status,
            mean=mean,
            std=std,
            threshold=threshold,
        )

    def __iter__(self):
        for key in self._fields:
            yield self[key]

    def __getitem__(self, key):
        if isinstance(key, int):
            return dict.__getitem__(self, self._fields[key])
        return dict.__getitem__(self, key)

    def __getattr__(self, name):
        if name in self._fields:
            return self[name]
        raise AttributeError(name)

    def __eq__(self, other):
        if isinstance(other, dict):
            return dict.__eq__(self, other)
        if isinstance(other, (tuple, list)):
            return tuple(self[k] for k in self._fields) == tuple(other)
        return NotImplemented


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold using population standard deviation."""
    n = int(n)
    if n <= 0:
        return _CDResult('NO_VALID_PIXELS', None, None, None)

    mean = float(sum_d) / float(n)
    var = float(sum_d2) / float(n) - mean * mean
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - float(k) * std
    return _CDResult('OK', mean, std, threshold)


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    # Import Earth Engine only inside the execution path so importing
    # solution.py does not initialize GEE or run the workflow.
    import ee
    import runner_io_main as rio

    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass'].rename('wc')
    obs = inputs['jrc_valid_obs'].rename('obs')

    pre = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post = ee.Image(cfg['post_id']).select('VV').toDouble()

    county_bool = county.unmask(0).gt(0).rename('m')
    pre_valid = pre.mask().gt(0).rename('m')
    post_valid = post.mask().gt(0).rename('m')
    stats_mask = county_bool.And(pre_valid).And(post_valid).rename('m')

    diff = post.subtract(pre).updateMask(stats_mask).rename('d')
    n_band = ee.Image.constant(1).updateMask(stats_mask).rename('n')

    stats_img = ee.Image.cat([
        n_band,
        diff,
        diff.pow(2).rename('d2'),
    ])

    tr = cfg['window_transform']
    left = tr[2]
    top = tr[5]
    right = left + cfg['width'] * tr[0]
    bottom = top + cfg['height'] * tr[4]
    xmin, xmax = sorted((left, right))
    ymin, ymax = sorted((bottom, top))

    geometry = ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(cfg['crs']),
        geodesic=False,
    )

    stats = stats_img.reduceRegion(
        reducer=ee.Reducer.sum().unweighted(),
        geometry=geometry,
        crs=cfg['crs'],
        crsTransform=tr,
        maxPixels=cfg['max_pixels'],
        tileScale=cfg['tile_scale'],
        bestEffort=False,
    ).getInfo()

    n = int(stats.get('n') or 0)
    sum_d = float(stats.get('d') or 0.0)
    sum_d2 = float(stats.get('d2') or 0.0)

    cd = cd_threshold(n, sum_d, sum_d2, cfg['k'])

    wc_known_class = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).rename('m')
    )
    wc_masked = wc.mask().Not().rename('m')
    obs_positive = obs.gt(0).unmask(0).rename('m')
    known = (
        wc_known_class
        .Or(wc_masked.And(obs_positive))
        .unmask(0)
        .gt(0)
        .rename('m')
    )
    permanent = wc.eq(3).unmask(0).gt(0).rename('m')

    if cd['status'] == 'OK':
        threshold = cd['threshold']
        flood = diff.lt(threshold).rename('m').And(permanent.Not().rename('m'))
        flood = flood.updateMask(stats_mask.And(known).rename('m')).rename('flood')
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename('flood')

    receipt = rio.save_raster(flood, 'flood')

    result = {
        'status': cd['status'],
        'n': n,
        'sum_d': sum_d if n > 0 else 0,
        'sum_d2': sum_d2 if n > 0 else 0,
        'mean': cd['mean'],
        'std': cd['std'],
        'threshold': cd['threshold'],
        'outputs': {'flood': receipt},
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False),
        encoding='utf-8',
    )
    print('DONE', cd['status'], n)


if __name__ == '__main__':
    main()
