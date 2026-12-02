import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    limits = [float(v) for v in threshold_range]
    n = len(counts)
    if n < 1 or len(edges) != n + 1 or len(limits) != 2:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Invalid histogram counts')
    if any(not math.isfinite(v) for v in edges + limits):
        raise ValueError('Non-finite edges or limits')
    if any(edges[i] >= edges[i + 1] for i in range(n)) or limits[0] > limits[1]:
        raise ValueError('Invalid edges or limits')
    empty = {'status': 'NO_VALID_SPLIT', 'split_index': None,
             'threshold': None, 'criterion': None}
    maximum = max(counts)
    if maximum == 0:
        return empty
    weights = [v / maximum for v in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    candidates = []
    for s in range(n - 1):
        boundary = edges[s + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue
        left = [i for i in range(s + 1) if counts[i] > 0]
        right = [i for i in range(s + 1, n) if counts[i] > 0]
        if len(left) < 2 or len(right) < 2:
            continue
        terms = []
        for indices in (left, right):
            mass = math.fsum(weights[i] for i in indices)
            p = mass / total
            mean = math.fsum((weights[i] / mass) * centres[i] for i in indices)
            variance = math.fsum((weights[i] / mass) * (centres[i] - mean) ** 2
                                 for i in indices)
            terms.append((p, variance))
        p0, v0 = terms[0]
        p1, v1 = terms[1]
        j = (1.0 + p0 * math.log(v0) + p1 * math.log(v1)
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        candidates.append((s, j))
    if not candidates:
        return empty
    minimum = min(j for _, j in candidates)
    s, j = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': float(edges[s + 1]),
            'criterion': float(j)}


def parse_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed nonempty histogram')
    result = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        edge, count = row
        if isinstance(edge, bool) or isinstance(count, bool):
            raise ValueError('Invalid histogram number')
        edge, count = float(edge), float(count)
        if not math.isfinite(edge) or abs(edge - edges[i]) > 1e-12:
            raise ValueError('Unexpected histogram edge')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        result.append(int(count) if count.is_integer() else count)
    return result


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24 as runner
    inputs = runner.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    width, height = task['width'], task['height']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in ((0, 0), (width, 0), (0, height), (width, height))]
    rect = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task['crs']), geodesic=False)
    histogram = task['histogram']
    low, high, bins = histogram['min'], histogram['max'], histogram['bins']
    edges = [low + i * (high - low) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(low, high, bins, False).unweighted()
    images = {}
    dates = {}
    water = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV').updateMask(county)
        images[date] = vv
        reduced = vv.reduceRegion(
            reducer=reducer, geometry=rect, crs=task['crs'],
            crsTransform=transform, maxPixels=task['max_pixels'],
            tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = parse_histogram(reduced.get('VV') if reduced else None, edges)
        split = kittler_split(counts, edges, task['threshold_range'])
        dates[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            water[date] = vv.lt(split['threshold']).rename(date + '_water')
        else:
            water[date] = vv.multiply(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    if all(dates[date]['status'] == 'OK' for date in ('pre', 'post')):
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        filled = wc.unmask(0, False)
        known = (filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3))
                 .Or(wc.mask().unmask(0, False).eq(0)
                     .And(obs.unmask(0, False).gt(0))))
        permanent = filled.eq(3)
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename('flood'))
        status = 'OK'
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
        status = 'NO_VALID_SPLIT'
    outputs = {}
    outputs['pre_water'] = runner.save_raster(water['pre'], 'pre_water')
    outputs['post_water'] = runner.save_raster(water['post'], 'post_water')
    outputs['flood'] = runner.save_raster(flood, 'flood')
    result = {'task_id': task['task_id'], 'status': status,
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
