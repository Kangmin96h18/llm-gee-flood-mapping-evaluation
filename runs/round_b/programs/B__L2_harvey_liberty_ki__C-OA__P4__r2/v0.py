import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Minimum-error split using population variances of bin centres."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    b = len(counts)
    if b < 1 or len(edges) != b + 1 or len(bounds) != 2:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Invalid counts')
    if any(not math.isfinite(v) for v in edges + bounds):
        raise ValueError('Nonfinite edge or threshold bound')
    if any(edges[i] >= edges[i + 1] for i in range(b)) or bounds[0] > bounds[1]:
        raise ValueError('Invalid edges or threshold range')
    no_result = dict(status='NO_VALID_SPLIT', split_index=None,
                     threshold=None, criterion=None)
    largest = max(counts)
    if largest == 0:
        return no_result
    # Rescaling leaves all probabilities and weighted population moments unchanged.
    weights = [c / largest for c in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(b)]
    candidates = []
    for s in range(b - 1):
        if not bounds[0] <= edges[s + 1] <= bounds[1]:
            continue
        left = [i for i in range(s + 1) if counts[i] > 0]
        right = [i for i in range(s + 1, b) if counts[i] > 0]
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
        if not math.isfinite(j):
            raise ValueError('Nonfinite criterion')
        candidates.append((s, j))
    if not candidates:
        return no_result
    minimum = min(j for _, j in candidates)
    s, j = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return dict(status='OK', split_index=int(s), threshold=edges[s + 1], criterion=float(j))


def decode_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed fixed histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        edge, count = row
        if isinstance(edge, bool) or isinstance(count, bool):
            raise ValueError('Boolean histogram value')
        edge, count = float(edge), float(count)
        if edge != edges[i] or not math.isfinite(count) or count < 0:
            raise ValueError('Invalid fixed histogram value')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24 as runner
    inputs = runner.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    width, height = task['width'], task['height']
    offsets = task['window_offsets_in_parent']
    a, b, c, d, e, f = transform
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x, y in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task['crs']), geodesic=False)
    hist = task['histogram']
    n = hist['bins']
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / n
             for i in range(n + 1)]
    reducer = ee.Reducer.fixedHistogram(hist['min'], hist['max'], n, False).unweighted()
    pre = ee.Image(task['pre_id']).select('VV').updateMask(county)
    post = ee.Image(task['post_id']).select('VV').updateMask(county)
    reduction_args = dict(reducer=reducer, geometry=rectangle,
                          crs=task['crs'], crsTransform=transform,
                          maxPixels=task['max_pixels'], tileScale=task['tile_scale'],
                          bestEffort=False)
    results = ee.Dictionary({
        'pre': pre.reduceRegion(**reduction_args),
        'post': post.reduceRegion(**reduction_args)
    }).getInfo()
    date_results = {}
    images = {}
    for name, vv in (('pre', pre), ('post', post)):
        raw = (results.get(name) or {}).get('VV')
        counts = decode_histogram(raw, edges)
        split = kittler_split(counts, edges, task['threshold_range'])
        date_results[name] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            images[name] = vv.lt(split['threshold']).rename(name + '_water')
        else:
            images[name] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(name + '_water')
    both_ok = all(date_results[name]['status'] == 'OK' for name in ('pre', 'post'))
    if both_ok:
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        filled = wc.unmask(0)
        known_explicit = filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3))
        wc_missing = wc.mask().unmask(0).eq(0)
        known = known_explicit.Or(wc_missing.And(obs.unmask(0).gt(0)))
        permanent = filled.eq(3)
        flood = (images['post'].And(images['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename('flood'))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    outputs = {}
    outputs['pre_water'] = runner.save_raster(images['pre'], 'pre_water')
    outputs['post_water'] = runner.save_raster(images['post'], 'post_water')
    outputs['flood'] = runner.save_raster(flood, 'flood')
    result = dict(task_id=task['task_id'], status='OK' if both_ok else 'NO_VALID_SPLIT',
                  pre=date_results['pre'], post=date_results['post'], outputs=outputs)
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False,
                                             indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
