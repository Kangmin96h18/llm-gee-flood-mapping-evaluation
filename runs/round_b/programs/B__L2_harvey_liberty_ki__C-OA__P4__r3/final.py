import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Minimum-error split of a weighted histogram, with boundary tie rule."""
    weights = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    n = len(weights)
    if n < 1 or len(edges) != n + 1:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in weights):
        raise ValueError('Invalid counts')
    if any(not math.isfinite(v) for v in edges):
        raise ValueError('Invalid edges')
    if any(edges[i] >= edges[i + 1] for i in range(n)):
        raise ValueError('Edges must be strictly increasing')
    if len(bounds) != 2 or any(not math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
        raise ValueError('Invalid threshold range')
    none = {'status': 'NO_VALID_SPLIT', 'split_index': None,
            'threshold': None, 'criterion': None}
    total = math.fsum(weights)
    if total == 0:
        return none
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    candidates = []
    for s in range(n - 1):
        if not bounds[0] <= edges[s + 1] <= bounds[1]:
            continue
        left = [i for i in range(s + 1) if weights[i] > 0]
        right = [i for i in range(s + 1, n) if weights[i] > 0]
        if len(left) < 2 or len(right) < 2:
            continue
        shares = []
        variances = []
        for indices in (left, right):
            mass = math.fsum(weights[i] for i in indices)
            mean = math.fsum((weights[i] / mass) * centres[i] for i in indices)
            variance = math.fsum((weights[i] / mass) * (centres[i] - mean) ** 2 for i in indices)
            shares.append(mass / total)
            variances.append(variance)
        p0, p1 = shares
        v0, v1 = variances
        criterion = (1.0 + p0 * math.log(v0) + p1 * math.log(v1)
                     - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(criterion):
            raise ValueError('Nonfinite criterion')
        candidates.append((s, criterion))
    if not candidates:
        return none
    minimum = min(j for _, j in candidates)
    s, criterion = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s),
            'threshold': float(edges[s + 1]), 'criterion': float(criterion)}


def decode_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed nonempty fixed histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        edge, count = row
        if isinstance(edge, bool) or isinstance(count, bool):
            raise ValueError('Malformed histogram number')
        if not isinstance(edge, (int, float)) or not isinstance(count, (int, float)):
            raise ValueError('Malformed histogram number')
        if not math.isfinite(edge) or abs(edge - edges[i]) > 1e-12:
            raise ValueError('Unexpected histogram layout')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(count)
    return counts


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    histogram = task['histogram']
    hmin, hmax, bins = histogram['min'], histogram['max'], histogram['bins']
    edges = [hmin + i * (hmax - hmin) / bins for i in range(bins + 1)]
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in ((0, 0), (task['width'], 0),
                                (0, task['height']), (task['width'], task['height']))]
    coords = [min(p[0] for p in corners), min(p[1] for p in corners),
              max(p[0] for p in corners), max(p[1] for p in corners)]
    region = ee.Geometry.Rectangle(coords, proj=ee.Projection(task['crs']), geodesic=False)
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, bins, False).unweighted()
    images = {}
    results = {}
    waters = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV')
        images[date] = vv
        reduction = vv.updateMask(county).reduceRegion(
            reducer=reducer, geometry=region, crs=task['crs'],
            crsTransform=transform, maxPixels=task['max_pixels'],
            tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = decode_histogram(None if reduction is None else reduction.get('VV'), edges)
        split = kittler_split(counts, edges, task['threshold_range'])
        results[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            waters[date] = vv.lt(split['threshold']).updateMask(county).rename(date + '_water')
        else:
            waters[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    if all(results[date]['status'] == 'OK' for date in ('pre', 'post')):
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        wc_present = wc.mask().unmask(0, False).gt(0)
        known_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
        known = known_class.Or(wc_present.Not().And(obs.unmask(0, False).gt(0)))
        permanent = wc.eq(3).unmask(0, False)
        flood = (waters['post'].And(waters['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename('flood'))
        status = 'OK'
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
        status = 'NO_VALID_SPLIT'
    outputs = {}
    for name, image in (('pre_water', waters['pre']), ('post_water', waters['post']), ('flood', flood)):
        outputs[name] = runner_io_s24.save_raster(image, name)
    result = {'task_id': task['task_id'], 'status': status,
              'pre': results['pre'], 'post': results['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
