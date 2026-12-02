import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Minimum-error split of a weighted histogram, with explicit index ties."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    b = len(counts)
    if b < 1 or len(edges) != b + 1:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Invalid histogram counts')
    if any(not math.isfinite(v) for v in edges) or any(edges[i] >= edges[i+1] for i in range(b)):
        raise ValueError('Invalid bin edges')
    if len(bounds) != 2 or any(not math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
        raise ValueError('Invalid threshold range')
    no_result = dict(status='NO_VALID_SPLIT', split_index=None, threshold=None, criterion=None)
    largest = max(counts)
    if largest == 0:
        return no_result
    weights = [v / largest for v in counts]
    centres = [edges[i] / 2.0 + edges[i+1] / 2.0 for i in range(b)]
    total = math.fsum(weights)
    candidates = []
    for s in range(b - 1):
        if not bounds[0] <= edges[s+1] <= bounds[1]:
            continue
        if sum(v > 0 for v in counts[:s+1]) < 2 or sum(v > 0 for v in counts[s+1:]) < 2:
            continue
        w0 = math.fsum(weights[:s+1])
        w1 = math.fsum(weights[s+1:])
        if w0 <= 0 or w1 <= 0:
            continue
        m0 = math.fsum(weights[i] * centres[i] for i in range(s+1)) / w0
        m1 = math.fsum(weights[i] * centres[i] for i in range(s+1, b)) / w1
        v0 = math.fsum(weights[i] * (centres[i] - m0)**2 for i in range(s+1)) / w0
        v1 = math.fsum(weights[i] * (centres[i] - m1)**2 for i in range(s+1, b)) / w1
        p0, p1 = w0 / total, w1 / total
        j = 1 + p0 * math.log(v0) + p1 * math.log(v1) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if not math.isfinite(j):
            raise ValueError('Nonfinite criterion')
        candidates.append((s, j))
    if not candidates:
        return no_result
    minimum = min(j for s, j in candidates)
    s, j = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return dict(status='OK', split_index=int(s), threshold=edges[s+1], criterion=float(j))


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('Malformed histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        left, count = float(row[0]), float(row[1])
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-12:
            raise ValueError('Unexpected histogram bin')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    width, height = task['width'], task['height']
    corners = [(a*x+b*y+c, d*x+e*y+f) for x, y in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task['crs']), geodesic=False)
    spec = task['histogram']
    bins = int(spec['bins'])
    edges = [spec['min'] + i * ((spec['max'] - spec['min']) / bins) for i in range(bins+1)]
    reducer = ee.Reducer.fixedHistogram(spec['min'], spec['max'], bins, False).unweighted()
    scenes = {}
    results = {}
    waters = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV').updateMask(county)
        scenes[date] = vv
        reduction = vv.reduceRegion(
            reducer=reducer, geometry=rectangle,
            crs=task['crs'], crsTransform=transform,
            maxPixels=task['max_pixels'], tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = parse_histogram((reduction or {}).get('VV'), edges)
        result = kittler_split(counts, edges, task['threshold_range'])
        results[date] = dict(result, histogram_counts=counts)
        if result['status'] == 'OK':
            waters[date] = vv.lt(result['threshold']).rename(date + '_water')
        else:
            waters[date] = vv.multiply(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    if all(results[date]['status'] == 'OK' for date in ('pre', 'post')):
        wc = inputs['jrc_waterclass']
        filled = wc.unmask(0, False)
        observed = inputs['jrc_valid_obs'].unmask(0, False).gt(0)
        masked = wc.mask().unmask(0, False).eq(0)
        known = filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3)).Or(masked.And(observed))
        permanent = filled.eq(3)
        flood = waters['post'].And(waters['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county).rename('flood')
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    outputs = {}
    outputs['pre_water'] = runner_io_s24.save_raster(waters['pre'], 'pre_water')
    outputs['post_water'] = runner_io_s24.save_raster(waters['post'], 'post_water')
    outputs['flood'] = runner_io_s24.save_raster(flood, 'flood')
    result = {
        'task_id': task['task_id'],
        'status': 'OK' if all(results[d]['status'] == 'OK' for d in ('pre', 'post')) else 'NO_VALID_SPLIT',
        'pre': results['pre'], 'post': results['post'], 'outputs': outputs,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
