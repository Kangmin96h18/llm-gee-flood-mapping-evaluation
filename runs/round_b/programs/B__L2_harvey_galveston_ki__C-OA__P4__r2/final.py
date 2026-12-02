import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    n = len(counts)
    if n < 1 or len(edges) != n + 1 or len(bounds) != 2:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Invalid counts')
    if any(not math.isfinite(v) for v in edges + bounds):
        raise ValueError('Nonfinite edge or bound')
    if any(edges[i] >= edges[i + 1] for i in range(n)) or bounds[0] > bounds[1]:
        raise ValueError('Invalid edge or threshold ordering')
    no_result = dict(status='NO_VALID_SPLIT', split_index=None, threshold=None, criterion=None)
    largest = max(counts)
    if largest == 0:
        return no_result
    weights = [v / largest for v in counts]
    total = math.fsum(weights)
    centers = [edges[i] * 0.5 + edges[i + 1] * 0.5 for i in range(n)]
    candidates = []
    for s in range(n - 1):
        boundary = edges[s + 1]
        if not bounds[0] <= boundary <= bounds[1]:
            continue
        if sum(v > 0 for v in counts[:s + 1]) < 2 or sum(v > 0 for v in counts[s + 1:]) < 2:
            continue
        moments = []
        for start, end in ((0, s + 1), (s + 1, n)):
            mass = math.fsum(weights[start:end])
            mean = math.fsum(weights[i] * centers[i] for i in range(start, end)) / mass
            variance = math.fsum(weights[i] * (centers[i] - mean) ** 2 for i in range(start, end)) / mass
            moments.append((mass / total, variance))
        p0, v0 = moments[0]
        p1, v1 = moments[1]
        objective = 1.0 + p0 * math.log(v0) + p1 * math.log(v1) - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        candidates.append((s, boundary, objective))
    if not candidates:
        return no_result
    minimum = min(item[2] for item in candidates)
    s, threshold, objective = next(item for item in candidates if item[2] <= minimum + 1e-12)
    return dict(status='OK', split_index=int(s), threshold=float(threshold), criterion=float(objective))


def histogram_counts(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed nonempty histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        left, count = float(row[0]), float(row[1])
        if not math.isfinite(left) or left != edges[i] or not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram bin')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import runner_io_s24
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    crs = task['crs']
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    w, h = task['width'], task['height']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in ((0, 0), (w, 0), (0, h), (w, h))]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(crs), geodesic=False)
    hist = task['histogram']
    n = hist['bins']
    edges = [hist['min'] + i * ((hist['max'] - hist['min']) / n) for i in range(n + 1)]
    reducer = ee.Reducer.fixedHistogram(hist['min'], hist['max'], n, False).unweighted()
    results = {}
    water = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV')
        reduction = vv.updateMask(county).reduceRegion(
            reducer=reducer, geometry=rectangle, crs=crs, crsTransform=transform,
            maxPixels=task['max_pixels'], tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = histogram_counts(reduction.get('VV') if reduction else None, edges)
        split = kittler_split(counts, edges, task['threshold_range'])
        results[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            water[date] = vv.lt(split['threshold']).updateMask(county).rename(date + '_water')
        else:
            water[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    filled_wc = wc.unmask(0)
    known = (filled_wc.eq(1).Or(filled_wc.eq(2)).Or(filled_wc.eq(3))
             .Or(wc.mask().unmask(0).eq(0).And(obs.unmask(0).gt(0))))
    permanent = filled_wc.eq(3)
    both_ok = all(results[date]['status'] == 'OK' for date in ('pre', 'post'))
    if both_ok:
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename('flood'))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    outputs = {}
    outputs['pre_water'] = runner_io_s24.save_raster(water['pre'], 'pre_water')
    outputs['post_water'] = runner_io_s24.save_raster(water['post'], 'post_water')
    outputs['flood'] = runner_io_s24.save_raster(flood, 'flood')
    result = dict(task_id=task['task_id'], status='OK' if both_ok else 'NO_VALID_SPLIT',
                  pre=results['pre'], post=results['post'], outputs=outputs)
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
