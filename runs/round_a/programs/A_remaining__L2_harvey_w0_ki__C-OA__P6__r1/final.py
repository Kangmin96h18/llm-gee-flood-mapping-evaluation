import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]
    b = len(counts)
    if b < 1 or len(edges) != b + 1 or len(bounds) != 2:
        raise ValueError('Invalid histogram dimensions')
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError('Invalid counts')
    if any(not math.isfinite(v) for v in edges + bounds):
        raise ValueError('Nonfinite edges or range')
    if any(edges[i] >= edges[i + 1] for i in range(b)) or bounds[0] > bounds[1]:
        raise ValueError('Invalid edges or range')
    no_result = {'status': 'NO_VALID_SPLIT', 'split_index': None,
                 'threshold': None, 'criterion': None}
    total = math.fsum(counts)
    if total == 0:
        return no_result
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(b)]
    candidates = []
    for s in range(b - 1):
        if not bounds[0] <= edges[s + 1] <= bounds[1]:
            continue
        groups = (list(range(s + 1)), list(range(s + 1, b)))
        if any(sum(counts[i] > 0 for i in group) < 2 for group in groups):
            continue
        shares, variances = [], []
        for group in groups:
            mass = math.fsum(counts[i] for i in group)
            weights = [(i, counts[i] / mass) for i in group if counts[i] > 0]
            mean = math.fsum(w * centres[i] for i, w in weights)
            variance = math.fsum(w * (centres[i] - mean) ** 2 for i, w in weights)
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
        return no_result
    minimum = min(j for s, j in candidates)
    s, criterion = next((s, j) for s, j in candidates if j <= minimum + 1e-12)
    return {'status': 'OK', 'split_index': int(s),
            'threshold': float(edges[s + 1]), 'criterion': float(criterion)}


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('Malformed nonempty histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError('Boolean histogram entry')
        if not isinstance(left, (int, float)) or not isinstance(count, (int, float)):
            raise ValueError('Nonnumeric histogram entry')
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-12:
            raise ValueError('Unexpected histogram bin')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    a, b, c, d, e, f = cfg['window_transform']
    width, height = cfg['width'], cfg['height']
    corners = [(a * col + b * row + c, d * col + e * row + f)
               for col, row in ((0, 0), (width, 0), (0, height), (width, height))]
    region = ee.Geometry.Rectangle(
        [min(p[0] for p in corners), min(p[1] for p in corners),
         max(p[0] for p in corners), max(p[1] for p in corners)],
        proj=ee.Projection(cfg['crs']), geodesic=False)
    hist = cfg['histogram']
    low, high, bins = hist['min'], hist['max'], hist['bins']
    if (low, high, bins) != (-40, 10, 256):
        raise ValueError('Unexpected histogram specification')
    edges = [low + i * (high - low) / bins for i in range(bins + 1)]
    images = {date: ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
              for date in ('pre', 'post')}
    dates, water = {}, {}
    for date in ('pre', 'post'):
        reduction = images[date].reduceRegion(
            reducer=ee.Reducer.fixedHistogram(low, high, bins, False).unweighted(),
            geometry=region, crs=cfg['crs'], crsTransform=cfg['window_transform'],
            maxPixels=cfg['max_pixels'], tileScale=cfg['tile_scale'], bestEffort=False
        ).getInfo()
        counts = parse_histogram(reduction.get('VV') if reduction else None, edges)
        split = kittler_split(counts, edges, cfg['threshold_range'])
        dates[date] = dict(split, histogram_counts=counts)
        if split['status'] == 'OK':
            water[date] = images[date].lt(split['threshold']).rename(date + '_water')
        else:
            water[date] = images[date].multiply(0).updateMask(ee.Image(0)).rename(date + '_water')
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    known_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    missing_class = wc.mask().unmask(0, False).eq(0)
    known = known_class.Or(missing_class.And(obs.gt(0).unmask(0, False)))
    permanent = wc.eq(3).unmask(0, False)
    flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county).rename('flood'))
    outputs = {}
    for name, image in [('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)]:
        outputs[name] = rio.save_raster(image, name)
    result = {'task_id': cfg['task_id'],
              'status': 'OK' if all(dates[date]['status'] == 'OK' for date in ('pre', 'post')) else 'NO_VALID_SPLIT',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
