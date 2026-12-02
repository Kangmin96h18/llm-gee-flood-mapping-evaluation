import json
import math


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def main():
    import runner_io_main
    import ee

    with open('task.json', 'r', encoding='utf-8') as f:
        task = json.load(f)
    inputs = runner_io_main.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    transform = task['window_transform']
    a, b, c, d, e, f = transform
    width, height = task['width'], task['height']
    corners = [(c, f), (c + a * width, f + d * width),
               (c + b * height, f + e * height),
               (c + a * width + b * height, f + d * width + e * height)]
    region = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task['crs']), geodesic=False)
    pre = ee.Image(task['pre_id']).select('VV').toDouble()
    post = ee.Image(task['post_id']).select('VV').toDouble()
    difference = post.subtract(pre).rename('d').updateMask(county)
    squared = difference.multiply(difference).rename('d2')
    reducer = ee.Reducer.count().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    stats = difference.addBands(squared).reduceRegion(
        reducer=reducer, geometry=region, crs=task['crs'],
        crsTransform=transform, maxPixels=task['max_pixels'],
        tileScale=task['tile_scale'], bestEffort=False).getInfo()
    n = int(stats.get('d_count') or 0)
    sum_d = float(stats['d_sum']) if n else 0
    sum_d2 = float(stats['d2_sum']) if n else 0
    calculated = cd_threshold(n, sum_d, sum_d2, task['k'])

    if calculated['status'] == 'OK':
        explicit_known = wc.gte(1).And(wc.lte(3)).unmask(0)
        absent = wc.mask().unmask(0).Not()
        observed = obs.gt(0).unmask(0)
        known = explicit_known.Or(absent.And(observed))
        permanent = wc.eq(3).unmask(0)
        flood = difference.lt(calculated['threshold']).And(permanent.Not())
        flood = flood.updateMask(known).updateMask(county).rename('flood')
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    receipt = runner_io_main.save_raster(flood, 'flood')
    result = {'status': calculated['status'], 'n': n,
              'sum_d': sum_d, 'sum_d2': sum_d2,
              'mean': calculated['mean'], 'std': calculated['std'],
              'threshold': calculated['threshold'], 'outputs': {'flood': receipt}}
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False)
        f.write('\n')


if __name__ == '__main__':
    main()
