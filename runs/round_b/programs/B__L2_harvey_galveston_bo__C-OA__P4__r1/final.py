import json
import math
from pathlib import Path


def _split_scores(edges, counts, threshold_range):
    n = len(counts)
    candidates = [s for s in range(n - 1)
                  if threshold_range[0] <= edges[s + 1] <= threshold_range[1]]
    if sum(c > 0 for c in counts) < 2 or not candidates:
        return []
    largest = max(counts)
    scaled = [float(c / largest) for c in counts]
    total = math.fsum(scaled)
    p = [c / total for c in scaled]
    centers = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    mean = math.fsum(w * x for w, x in zip(p, centers))
    variance = math.fsum(w * (x - mean) ** 2 for w, x in zip(p, centers))
    scores = []
    for s in candidates:
        p0 = math.fsum(p[:s + 1])
        p1 = math.fsum(p[s + 1:])
        if p0 == 0 or p1 == 0:
            continue
        m0 = math.fsum(p[i] * centers[i] for i in range(s + 1)) / p0
        m1 = math.fsum(p[i] * centers[i] for i in range(s + 1, n)) / p1
        eta = p0 * p1 * (m0 - m1) ** 2 / variance
        scores.append((s, float(eta)))
    return scores


def bmax_otsu(payload):
    edges = [float(x) for x in payload['bin_edges']]
    tiles = payload['tiles']
    bounds = payload['threshold_range']
    cutoff = payload['bmax_cutoff']
    bmax = []
    selected = []
    for i, tile in enumerate(tiles):
        value = None
        if 2 * tile['valid_pixels'] >= tile['tile_pixels']:
            scores = _split_scores(edges, tile['counts'], bounds)
            if scores:
                value = float(max(v for _, v in scores))
        bmax.append(value)
        if value is not None and value > cutoff:
            selected.append(int(i))
    result = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return result
    pooled = [math.fsum(tiles[i]['counts'][b] for i in selected)
              for b in range(len(edges) - 1)]
    scores = _split_scores(edges, pooled, bounds)
    maximum = max(v for _, v in scores)
    split, criterion = next((s, v) for s, v in scores if v >= maximum - 1e-12)
    result.update(status='OK', split_index=int(split),
                  threshold=float(edges[split + 1]), criterion=float(criterion))
    return result


def _histogram_counts(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('Malformed non-empty histogram')
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('Malformed histogram row')
        left, count = float(row[0]), float(row[1])
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-9:
            raise ValueError('Histogram edge mismatch')
        if not math.isfinite(count) or count < 0:
            raise ValueError('Invalid histogram count')
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import runner_io_s24
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    crs = task['crs']
    projection = ee.Projection(crs)
    histogram = task['histogram']
    bins = int(histogram['bins'])
    low, high = histogram['min'], histogram['max']
    edges = [low + i * (high - low) / bins for i in range(bins + 1)]
    size = int(task['tile_size'])
    width, height = int(task['width']), int(task['height'])
    offsets = task['window_offsets_in_parent']
    # The affine already describes the local window; parent offsets are not
    # applied a second time.
    if width % size or height % size:
        raise ValueError('Incomplete tile grid')

    def rectangle(row, col):
        a, b, c, d, e, f = transform
        points = [(a * x + b * y + c, d * x + e * y + f)
                  for x, y in [(col, row), (col + size, row),
                               (col, row + size), (col + size, row + size)]]
        return ee.Geometry.Rectangle(
            [min(p[0] for p in points), min(p[1] for p in points),
             max(p[0] for p in points), max(p[1] for p in points)],
            proj=projection, geodesic=False)

    regions = [rectangle(r, c) for r in range(0, height, size)
               for c in range(0, width, size)]
    reducer = ee.Reducer.fixedHistogram(low, high, bins, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    images = {date: ee.Image(task[date + '_id']).select('VV').updateMask(county)
              for date in ('pre', 'post')}
    dates = {}
    for date in ('pre', 'post'):
        records = []
        for start in range(0, len(regions), 8):
            requests = [images[date].reduceRegion(
                reducer=reducer, geometry=region, crs=crs,
                crsTransform=transform, maxPixels=task['max_pixels'],
                tileScale=task['tile_scale'], bestEffort=False)
                for region in regions[start:start + 8]]
            records.extend(ee.List(requests).getInfo())
        tiles = []
        for record in records:
            raw_count = record.get('VV_count')
            valid = 0 if raw_count is None else int(raw_count)
            if raw_count is not None and valid != raw_count:
                raise ValueError('Noninteger valid-pixel count')
            if not 0 <= valid <= size * size:
                raise ValueError('Invalid valid-pixel count')
            tiles.append({'counts': _histogram_counts(record.get('VV_histogram'), edges),
                          'valid_pixels': valid, 'tile_pixels': size * size})
        payload = {'bin_edges': edges, 'tiles': tiles,
                   'bmax_cutoff': task['bmax_cutoff'],
                   'threshold_range': task['threshold_range']}
        result = bmax_otsu(payload)
        result['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        result['pooled_histogram_counts'] = [
            sum(tiles[i]['counts'][b] for i in result['selected_tiles'])
            for b in range(bins)]
        dates[date] = result

    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0)).updateMask(county)
    water = {}
    for date in ('pre', 'post'):
        water[date] = (images[date].lt(dates[date]['threshold'])
                       if dates[date]['status'] == 'OK' else empty)
    both_ok = all(dates[d]['status'] == 'OK' for d in ('pre', 'post'))
    if both_ok:
        raw_wc = inputs['jrc_waterclass']
        wc = raw_wc.unmask(0, False)
        wc_valid = raw_wc.mask().unmask(0, False).gt(0)
        obs = inputs['jrc_valid_obs'].unmask(0, False)
        known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(wc_valid.Not().And(obs.gt(0)))
        permanent = wc.eq(3)
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county)
    else:
        flood = empty
    outputs = {}
    for name, image in [('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image.rename(name), name)
    result = {'status': 'OK' if both_ok else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
