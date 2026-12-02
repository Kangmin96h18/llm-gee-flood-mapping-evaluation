import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Minimum-error histogram split using population within-class variances."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    if not counts or len(edges) != len(counts) + 1:
        raise ValueError('invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('invalid counts')
    if any(not math.isfinite(v) for v in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('invalid edges')
    if len(bounds) != 2 or any(not math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
        raise ValueError('invalid threshold range')
    empty = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    total = math.fsum(counts)
    if total == 0:
        return empty
    centers = [a / 2.0 + b / 2.0 for a, b in zip(edges, edges[1:])]
    candidates = []
    for s in range(len(counts) - 1):
        if not bounds[0] <= edges[s + 1] <= bounds[1]:
            continue
        left = [(centers[i], counts[i]) for i in range(s + 1) if counts[i] > 0]
        right = [(centers[i], counts[i]) for i in range(s + 1, len(counts)) if counts[i] > 0]
        # The positive-bin rule, rather than a roundoff-sensitive variance test.
        if len(left) < 2 or len(right) < 2:
            continue
        n0 = math.fsum(w for x, w in left)
        n1 = math.fsum(w for x, w in right)
        p0, p1 = n0 / total, n1 / total
        m0 = math.fsum(x * (w / n0) for x, w in left)
        m1 = math.fsum(x * (w / n1) for x, w in right)
        v0 = math.fsum((w / n0) * (x - m0) ** 2 for x, w in left)
        v1 = math.fsum((w / n1) * (x - m1) ** 2 for x, w in right)
        j = 1.0 + p0 * math.log(v0) + p1 * math.log(v1) - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        candidates.append((s, j))
    if not candidates:
        return empty
    best = min(j for s, j in candidates)
    s, j = next((s, j) for s, j in candidates if j <= best + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': edges[s + 1], 'criterion': float(j)}


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or (isinstance(raw, list) and len(raw) == 0):
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('malformed histogram')
    result = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('malformed histogram row')
        x, n = row
        if isinstance(x, bool) or isinstance(n, bool) or not isinstance(x, (int, float)) or not isinstance(n, (int, float)):
            raise ValueError('non-numeric histogram')
        if not math.isfinite(x) or abs(x - edges[i]) > 1e-12 or not math.isfinite(n) or n < 0:
            raise ValueError('invalid histogram values')
        result.append(int(n) if n == int(n) else float(n))
    return result


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    width, height = task['width'], task['height']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task['crs']), geodesic=False)
    hist = task['histogram']
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / hist['bins']
             for i in range(hist['bins'] + 1)]
    reducer = ee.Reducer.fixedHistogram(hist['min'], hist['max'], hist['bins'], False).unweighted()
    vv = {}
    dates = {}
    water = {}
    for date in ('pre', 'post'):
        image = ee.Image(task[date + '_id']).select('VV').updateMask(county)
        vv[date] = image
        reduction = image.reduceRegion(
            reducer=reducer, geometry=rectangle, crs=task['crs'],
            crsTransform=transform, maxPixels=task['max_pixels'],
            tileScale=task['tile_scale'], bestEffort=False).getInfo()
        counts = parse_histogram((reduction or {}).get('VV'), edges)
        split = kittler_split(counts, edges, task['threshold_range'])
        dates[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            water[date] = image.lt(split['threshold']).rename(date + '_water')
        else:
            water[date] = image.multiply(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    wc_raw = inputs['jrc_waterclass']
    wc = wc_raw.unmask(0, False)
    wc_valid = wc_raw.mask().unmask(0, False).gt(0)
    obs = inputs['jrc_valid_obs'].unmask(0, False)
    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(wc_valid.Not().And(obs.gt(0)))
    permanent = wc.eq(3)
    flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county).rename('flood'))
    outputs = {}
    for name, image in [('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image, name)
    result = {
        'task_id': task['task_id'],
        'status': 'OK' if all(dates[d]['status'] == 'OK' for d in ('pre', 'post')) else 'NO_VALID_SPLIT',
        'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
