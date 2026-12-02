import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    if len(counts) < 1 or len(edges) != len(counts) + 1:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Invalid counts')
    if any(not math.isfinite(v) for v in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Invalid edges')
    lo, hi = map(float, threshold_range)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError('Invalid threshold range')
    no_result = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    scale = max(counts)
    if scale == 0:
        return no_result
    # Rescaling all weights does not change any class share or moment.
    weights = [v / scale for v in counts]
    centres = [a / 2 + b / 2 for a, b in zip(edges, edges[1:])]
    total = math.fsum(weights)
    candidates = []
    for s in range(len(counts) - 1):
        if not lo <= edges[s + 1] <= hi:
            continue
        left = [i for i in range(s + 1) if counts[i] > 0]
        right = [i for i in range(s + 1, len(counts)) if counts[i] > 0]
        if len(left) < 2 or len(right) < 2:
            continue
        terms = []
        for indices in (left, right):
            mass = math.fsum(weights[i] for i in indices)
            mean = math.fsum(weights[i] * centres[i] for i in indices) / mass
            variance = math.fsum(weights[i] * (centres[i] - mean) ** 2 for i in indices) / mass
            p = mass / total
            terms.append((p, variance))
        j = 1 + math.fsum(p * math.log(v) - 2 * p * math.log(p) for p, v in terms)
        candidates.append((s, j))
    if not candidates:
        return no_result
    minimum = min(j for s, j in candidates)
    s, j = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(j)}


def parse_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed nonempty fixed histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        edge, count = map(float, row)
        if not math.isfinite(edge) or abs(edge - edges[i]) > 1e-10:
            raise ValueError('Incorrect histogram edge')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import runner_io_s24 as rio
    import ee

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    a, b, c, d, e, f = cfg['window_transform']
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x, y in ((0, 0), (cfg['width'], 0), (0, cfg['height']), (cfg['width'], cfg['height']))]
    geometry = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    hist = cfg['histogram']
    n = hist['bins']
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / n for i in range(n + 1)]
    reducer = ee.Reducer.fixedHistogram(hist['min'], hist['max'], n, False).unweighted()
    dates, water = {}, {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        reduced = image.reduceRegion(
            reducer=reducer, geometry=geometry, crs=cfg['crs'],
            crsTransform=cfg['window_transform'], maxPixels=cfg['max_pixels'],
            tileScale=cfg['tile_scale'], bestEffort=False).getInfo()
        counts = parse_histogram((reduced or {}).get('VV'), edges)
        split = kittler_split(counts, edges, cfg['threshold_range'])
        dates[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            water[date] = image.lt(split['threshold'])
        else:
            water[date] = image.multiply(0).updateMask(ee.Image.constant(0))
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    known_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    missing_class = wc.mask().unmask(0, False).eq(0)
    known = known_class.Or(missing_class.And(obs.gt(0).unmask(0, False)))
    permanent = wc.eq(3).unmask(0, False)
    flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county)
    outputs = {}
    for name, image in (('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)):
        outputs[name] = rio.save_raster(image, name)
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if all(dates[k]['status'] == 'OK' for k in ('pre', 'post')) else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
