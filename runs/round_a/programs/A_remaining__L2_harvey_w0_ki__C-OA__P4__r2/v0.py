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
        raise ValueError('Invalid counts')
    if any(not math.isfinite(v) for v in edges + limits):
        raise ValueError('Non-finite boundaries')
    if any(edges[i] >= edges[i + 1] for i in range(n)) or limits[0] > limits[1]:
        raise ValueError('Invalid boundaries')
    empty = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    maximum = max(counts)
    if maximum == 0:
        return empty
    weights = [c / maximum for c in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    candidates = []
    for s in range(n - 1):
        boundary = edges[s + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue
        if sum(c > 0 for c in counts[:s + 1]) < 2 or sum(c > 0 for c in counts[s + 1:]) < 2:
            continue
        w0 = math.fsum(weights[:s + 1])
        w1 = math.fsum(weights[s + 1:])
        p0, p1 = w0 / total, w1 / total
        m0 = math.fsum((weights[i] / w0) * centres[i] for i in range(s + 1))
        m1 = math.fsum((weights[i] / w1) * centres[i] for i in range(s + 1, n))
        v0 = math.fsum((weights[i] / w0) * (centres[i] - m0) ** 2 for i in range(s + 1))
        v1 = math.fsum((weights[i] / w1) * (centres[i] - m1) ** 2 for i in range(s + 1, n))
        j = 1.0 + p0 * math.log(v0) + p1 * math.log(v1) - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        candidates.append((s, boundary, j))
    if not candidates:
        return empty
    minimum = min(item[2] for item in candidates)
    s, threshold, criterion = next(item for item in candidates if item[2] <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': float(threshold), 'criterion': float(criterion)}


def histogram_counts(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('Malformed histogram')
    result = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError('Malformed histogram numbers')
        left, count = float(left), float(count)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
            raise ValueError('Unexpected histogram bin')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        result.append(int(count) if count.is_integer() else count)
    return result


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    crs = task['crs']
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    width, height = task['width'], task['height']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in [(0, 0), (width, 0), (0, height), (width, height)]]
    rectangle = ee.Geometry.Rectangle(
        [min(p[0] for p in corners), min(p[1] for p in corners),
         max(p[0] for p in corners), max(p[1] for p in corners)],
        proj=ee.Projection(crs), geodesic=False)
    hist = task['histogram']
    bins = hist['bins']
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / bins for i in range(bins + 1)]
    county = inputs['county_mask']
    scenes = {date: ee.Image(task[date + '_id']).select('VV') for date in ('pre', 'post')}
    dates = {}
    waters = {}
    for date in ('pre', 'post'):
        vv = scenes[date]
        reduction = vv.updateMask(county).reduceRegion(
            reducer=ee.Reducer.fixedHistogram(hist['min'], hist['max'], bins, False).unweighted(),
            geometry=rectangle, crs=crs, crsTransform=transform,
            maxPixels=task['max_pixels'], tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = histogram_counts(reduction.get('VV'), edges)
        selected = kittler_split(counts, edges, task['threshold_range'])
        dates[date] = dict(selected, histogram_counts=counts)
        if selected['status'] == 'OK':
            waters[date] = vv.lt(selected['threshold']).updateMask(county).rename(date + '_water')
        else:
            waters[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    both_ok = all(dates[date]['status'] == 'OK' for date in ('pre', 'post'))
    if both_ok:
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        filled = wc.unmask(0, False)
        known_explicit = filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3))
        wc_missing = wc.mask().unmask(0, False).eq(0)
        known = known_explicit.Or(wc_missing.And(obs.unmask(0, False).gt(0)))
        permanent = filled.eq(3)
        flood = waters['post'].And(waters['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county).rename('flood')
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    outputs = {}
    outputs['pre_water'] = runner_io_s24.save_raster(waters['pre'], 'pre_water')
    outputs['post_water'] = runner_io_s24.save_raster(waters['post'], 'post_water')
    outputs['flood'] = runner_io_s24.save_raster(flood, 'flood')
    result = {'task_id': task['task_id'], 'status': 'OK' if both_ok else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
