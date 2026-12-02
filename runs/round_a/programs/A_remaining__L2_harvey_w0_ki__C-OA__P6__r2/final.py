import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    b = len(counts)
    if b < 1 or len(edges) != b + 1:
        raise ValueError('Histogram dimensions are invalid')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Counts must be finite and nonnegative')
    if any(not math.isfinite(v) for v in edges) or any(edges[i] >= edges[i + 1] for i in range(b)):
        raise ValueError('Edges must be finite and strictly increasing')
    if len(bounds) != 2 or any(not math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
        raise ValueError('Invalid threshold range')
    no_result = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    maximum = max(counts)
    if maximum == 0:
        return no_result
    # A common normalization does not change either the shares or the moments.
    weights = [v / maximum for v in counts]
    total = math.fsum(weights)
    centres = [edges[i] * 0.5 + edges[i + 1] * 0.5 for i in range(b)]
    candidates = []
    for s in range(b - 1):
        if not bounds[0] <= edges[s + 1] <= bounds[1]:
            continue
        classes = (range(s + 1), range(s + 1, b))
        if any(sum(counts[i] > 0 for i in indices) < 2 for indices in classes):
            continue
        moments = []
        for indices in classes:
            mass = math.fsum(weights[i] for i in indices)
            mean = math.fsum((weights[i] / mass) * centres[i] for i in indices)
            variance = math.fsum((weights[i] / mass) * (centres[i] - mean) ** 2 for i in indices)
            moments.append((mass / total, variance))
        (p0, v0), (p1, v1) = moments
        criterion = (1.0 + p0 * math.log(v0) + p1 * math.log(v1)
                     - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(criterion):
            raise ValueError('Nonfinite criterion')
        candidates.append((s, criterion))
    if not candidates:
        return no_result
    minimum = min(j for _, j in candidates)
    s, criterion = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(criterion)}


def histogram_counts(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('Malformed nonempty fixed histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        left, count = map(float, row)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
            raise ValueError('Unexpected histogram bin boundary')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    import ee

    a, b, c, d, e, f = cfg['window_transform']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col in (0, cfg['width']) for row in (0, cfg['height'])]
    xs, ys = zip(*corners)
    rectangle = ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                      proj=ee.Projection(cfg['crs']), geodesic=False)
    args = {'geometry': rectangle, 'crs': cfg['crs'],
            'crsTransform': cfg['window_transform'], 'maxPixels': cfg['max_pixels'],
            'tileScale': cfg['tile_scale'], 'bestEffort': False}
    spec = cfg['histogram']
    bins = int(spec['bins'])
    edges = [spec['min'] + i * (spec['max'] - spec['min']) / bins for i in range(bins + 1)]
    county = inputs['county_mask']
    dates, water = {}, {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        reduced = image.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(spec['min'], spec['max'], bins, False).unweighted(),
            **args).getInfo()
        counts = histogram_counts((reduced or {}).get('VV'), edges)
        split = kittler_split(counts, edges, cfg['threshold_range'])
        dates[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            water[date] = image.lt(split['threshold']).rename(date + '_water')
        else:
            water[date] = image.multiply(0).updateMask(ee.Image(0)).rename(date + '_water')

    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
    permanent = wc.eq(3).unmask(0, False)
    flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county).rename('flood'))
    images = {'pre_water': water['pre'], 'post_water': water['post'], 'flood': flood}
    outputs = {name: rio.save_raster(image, name) for name, image in images.items()}
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if all(d['status'] == 'OK' for d in dates.values()) else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
