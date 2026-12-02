import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    counts = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    if not counts or len(edges) != len(counts) + 1:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(c) or c < 0 for c in counts):
        raise ValueError('Invalid counts')
    if any(not math.isfinite(e) for e in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Invalid bin edges')
    lo, hi = map(float, threshold_range)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError('Invalid threshold range')
    no_result = {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    largest = max(counts)
    if largest == 0:
        return no_result
    weights = [c / largest for c in counts]
    centres = [a / 2 + b / 2 for a, b in zip(edges, edges[1:])]
    total = math.fsum(weights)
    candidates = []
    for s in range(len(counts) - 1):
        if not lo <= edges[s + 1] <= hi:
            continue
        groups = (range(s + 1), range(s + 1, len(counts)))
        stats = []
        for group in groups:
            positive = [i for i in group if counts[i] > 0]
            if len(positive) < 2:
                break
            mass = math.fsum(weights[i] for i in positive)
            mean = math.fsum((weights[i] / mass) * centres[i] for i in positive)
            variance = math.fsum((weights[i] / mass) * (centres[i] - mean) ** 2 for i in positive)
            stats.append((mass / total, variance))
        if len(stats) != 2:
            continue
        p0, v0 = stats[0]
        p1, v1 = stats[1]
        objective = 1 + p0 * math.log(v0) + p1 * math.log(v1) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        candidates.append((s, objective))
    if not candidates:
        return no_result
    minimum = min(j for s, j in candidates)
    s, objective = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(objective)}


def parse_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed fixed histogram')
    counts = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('Malformed histogram row')
        left, count = map(float, pair)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
            raise ValueError('Unexpected histogram edge')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import runner_io_s24 as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    import ee
    county = inputs['county_mask']
    a, b, c, d, e, f = cfg['window_transform']
    w, h = cfg['width'], cfg['height']
    corners = [(c + a * col + b * row, f + d * col + e * row) for col, row in ((0, 0), (w, 0), (0, h), (w, h))]
    rectangle = ee.Geometry.Rectangle([min(x for x, y in corners), min(y for x, y in corners), max(x for x, y in corners), max(y for x, y in corners)], proj=ee.Projection(cfg['crs']), geodesic=False)
    hist = cfg['histogram']
    n = int(hist['bins'])
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / n for i in range(n + 1)]
    dates, waters = {}, {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        reduced = image.reduceRegion(reducer=ee.Reducer.fixedHistogram(hist['min'], hist['max'], n, False).unweighted(), geometry=rectangle, crs=cfg['crs'], crsTransform=cfg['window_transform'], maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'], bestEffort=False).getInfo()
        counts = parse_histogram((reduced or {}).get('VV'), edges)
        split = kittler_split(counts, edges, cfg['threshold_range'])
        dates[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            waters[date] = image.lt(split['threshold']).rename(date + '_water')
        else:
            waters[date] = image.multiply(0).updateMask(ee.Image(0)).rename(date + '_water')
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    wc_value = wc.unmask(0, False)
    wc_present = wc.mask().unmask(0, False).gt(0)
    known = wc_value.eq(1).Or(wc_value.eq(2)).Or(wc_value.eq(3)).Or(wc_present.Not().And(obs.unmask(0, False).gt(0)))
    permanent = wc_value.eq(3)
    flood = waters['post'].And(waters['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county).rename('flood')
    outputs = {}
    for name, image in (('pre_water', waters['pre']), ('post_water', waters['post']), ('flood', flood)):
        outputs[name] = rio.save_raster(image, name)
    result = {'task_id': cfg['task_id'], 'status': 'OK' if all(dates[d]['status'] == 'OK' for d in ('pre', 'post')) else 'NO_VALID_SPLIT', 'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
