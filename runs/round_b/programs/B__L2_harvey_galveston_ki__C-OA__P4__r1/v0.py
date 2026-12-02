import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Minimum-error split of a histogram, using population variances."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    if not counts or len(edges) != len(counts) + 1:
        raise ValueError('incompatible histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('invalid counts')
    if any(not math.isfinite(v) for v in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('invalid bin edges')
    if len(threshold_range) != 2:
        raise ValueError('invalid threshold range')
    lo, hi = map(float, threshold_range)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError('invalid threshold range')
    empty = dict(status='NO_VALID_SPLIT', split_index=None, threshold=None, criterion=None)
    largest = max(counts)
    if largest == 0:
        return empty
    weights = [c / largest for c in counts]
    total = math.fsum(weights)
    centres = [a / 2.0 + b / 2.0 for a, b in zip(edges, edges[1:])]
    candidates = []
    for s in range(len(counts) - 1):
        if not lo <= edges[s + 1] <= hi:
            continue
        groups = (range(s + 1), range(s + 1, len(counts)))
        if any(sum(counts[i] > 0 for i in group) < 2 for group in groups):
            continue
        shares, variances = [], []
        for group in groups:
            mass = math.fsum(weights[i] for i in group)
            mean = math.fsum((weights[i] / mass) * centres[i] for i in group)
            variance = math.fsum((weights[i] / mass) * (centres[i] - mean) ** 2 for i in group)
            shares.append(mass / total)
            variances.append(variance)
        p0, p1 = shares
        v0, v1 = variances
        criterion = (1.0 + p0 * math.log(v0) + p1 * math.log(v1)
                     - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(criterion):
            raise ValueError('nonfinite criterion')
        candidates.append((s, criterion))
    if not candidates:
        return empty
    minimum = min(j for _, j in candidates)
    split, criterion = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return dict(status='OK', split_index=int(split), threshold=edges[split + 1], criterion=float(criterion))


def decode_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('malformed nonempty histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('malformed histogram row')
        left, count = row
        if isinstance(left, bool) or not isinstance(left, (int, float)) or not math.isfinite(left) or abs(left - edges[i]) > 1e-12:
            raise ValueError('unexpected histogram edge')
        if isinstance(count, bool) or not isinstance(count, (int, float)) or not math.isfinite(count) or count < 0:
            raise ValueError('invalid histogram count')
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    w, h = task['width'], task['height']
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x, y in ((0, 0), (w, 0), (0, h), (w, h))]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task['crs']), geodesic=False)
    hist = task['histogram']
    n = hist['bins']
    edges = [hist['min'] + i * ((hist['max'] - hist['min']) / n) for i in range(n + 1)]
    reducer = ee.Reducer.fixedHistogram(hist['min'], hist['max'], n, False).unweighted()
    scenes = {}
    results = {}
    water = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV')
        scenes[date] = vv
        reduction = vv.updateMask(county).reduceRegion(
            reducer=reducer, geometry=rectangle, crs=task['crs'],
            crsTransform=transform, maxPixels=task['max_pixels'],
            tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = decode_histogram((reduction or {}).get('VV'), edges)
        result = kittler_split(counts, edges, task['threshold_range'])
        results[date] = dict(result, histogram_counts=counts)
        if result['status'] == 'OK':
            water[date] = vv.lt(result['threshold']).updateMask(county).rename(date + '_water')
        else:
            water[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    if all(results[date]['status'] == 'OK' for date in ('pre', 'post')):
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        present = wc.mask().unmask(0, False).gt(0)
        filled = wc.unmask(0, False)
        known = (filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3))
                 .Or(present.Not().And(obs.unmask(0, False).gt(0))))
        permanent = filled.eq(3)
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename('flood'))
        status = 'OK'
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
        status = 'NO_VALID_SPLIT'
    outputs = {}
    outputs['pre_water'] = runner_io_s24.save_raster(water['pre'], 'pre_water')
    outputs['post_water'] = runner_io_s24.save_raster(water['post'], 'post_water')
    outputs['flood'] = runner_io_s24.save_raster(flood, 'flood')
    result = dict(task_id=task['task_id'], status=status,
                  pre=results['pre'], post=results['post'], outputs=outputs)
    Path('result.json').write_text(json.dumps(result, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
