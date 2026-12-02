import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    n = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n)]
    lo, hi = payload['threshold_range']
    candidates = [i for i in range(n - 1) if lo <= edges[i + 1] <= hi]

    def scores(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        largest = max(counts)
        scaled = [float(c / largest) for c in counts]
        total = math.fsum(scaled)
        weights = [c / total for c in scaled]
        mean = math.fsum(p * x for p, x in zip(weights, centers))
        variance = math.fsum(p * (x - mean) ** 2 for p, x in zip(weights, centers))
        ans = []
        for s in candidates:
            p0 = math.fsum(weights[:s + 1])
            p1 = math.fsum(weights[s + 1:])
            if p0 <= 0 or p1 <= 0:
                continue
            m0 = math.fsum(weights[i] * centers[i] for i in range(s + 1)) / p0
            m1 = math.fsum(weights[i] * centers[i] for i in range(s + 1, n)) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            ans.append((s, float(eta)))
        return ans

    tiles = payload['tiles']
    tile_bmax = []
    selected = []
    for i, tile in enumerate(tiles):
        values = scores(tile['counts']) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else []
        best = max((v for _, v in values), default=None)
        tile_bmax.append(best)
        if best is not None and best > payload['bmax_cutoff']:
            selected.append(i)
    result = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return result
    pooled = [math.fsum(tiles[t]['counts'][i] for t in selected) for i in range(n)]
    values = scores(pooled)
    maximum = max(v for _, v in values)
    s, criterion = next((s, v) for s, v in values if v >= maximum - 1e-12)
    result.update(status='OK', split_index=int(s), threshold=float(edges[s + 1]), criterion=float(criterion))
    return result


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    pre = ee.Image(task['pre_id']).select('VV').rename('pre').updateMask(county)
    post = ee.Image(task['post_id']).select('VV').rename('post').updateMask(county)
    paired = pre.addBands(post)
    transform = task['window_transform']
    crs = task['crs']
    projection = ee.Projection(crs)
    hist_spec = task['histogram']
    minimum, maximum, bins = hist_spec['min'], hist_spec['max'], hist_spec['bins']
    edges = [minimum + (maximum - minimum) * i / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(minimum, maximum, bins, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    tile_size = task['tile_size']
    rows = task['height'] // tile_size
    cols = task['width'] // tile_size
    a, b, c, d, e, f = transform

    def rectangle(row, col):
        points = [(a * x + b * y + c, d * x + e * y + f)
                  for x in (col, col + tile_size) for y in (row, row + tile_size)]
        return ee.Geometry.Rectangle(
            [min(p[0] for p in points), min(p[1] for p in points),
             max(p[0] for p in points), max(p[1] for p in points)],
            proj=projection, geodesic=False)

    def parse_histogram(raw):
        if raw is None or raw == []:
            return [0] * bins
        if not isinstance(raw, list) or len(raw) != bins:
            raise ValueError('Malformed non-empty fixed histogram')
        counts = []
        for i, pair in enumerate(raw):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('Malformed histogram row')
            left, count = pair
            if not isinstance(left, (int, float)) or not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
                raise ValueError('Unexpected histogram edge')
            if not isinstance(count, (int, float)) or not math.isfinite(count) or count < 0 or int(count) != count:
                raise ValueError('Invalid histogram count')
            counts.append(int(count))
        return counts

    records = {'pre': [], 'post': []}
    for start in range(0, rows * cols, 8):
        batch = []
        for tid in range(start, min(start + 8, rows * cols)):
            row, col = divmod(tid, cols)
            batch.append(paired.reduceRegion(
                reducer=reducer, geometry=rectangle(row * tile_size, col * tile_size),
                crs=crs, crsTransform=transform, maxPixels=task['max_pixels'],
                tileScale=task['tile_scale'], bestEffort=False))
        reductions = ee.List(batch).getInfo()
        for reduction in reductions:
            for date in ('pre', 'post'):
                valid = reduction.get(date + '_count')
                valid = 0 if valid is None else valid
                if not isinstance(valid, (int, float)) or not math.isfinite(valid) or int(valid) != valid:
                    raise ValueError('Invalid valid-pixel count')
                records[date].append({'counts': parse_histogram(reduction.get(date + '_histogram')),
                                      'valid_pixels': int(valid), 'tile_pixels': tile_size * tile_size})

    results = {}
    for date in ('pre', 'post'):
        tiles = records[date]
        answer = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                            'bmax_cutoff': task['bmax_cutoff'],
                            'threshold_range': task['threshold_range']})
        answer['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        answer['pooled_histogram_counts'] = [sum(tiles[t]['counts'][i] for t in answer['selected_tiles'])
                                             for i in range(bins)]
        results[date] = answer

    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    pre_water = pre.lt(results['pre']['threshold']) if results['pre']['status'] == 'OK' else empty
    post_water = post.lt(results['post']['threshold']) if results['post']['status'] == 'OK' else empty
    both_ok = all(results[date]['status'] == 'OK' for date in ('pre', 'post'))
    if both_ok:
        waterclass = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        present = waterclass.mask().unmask(0, False).gt(0)
        wc = waterclass.unmask(0, False)
        known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(
            present.Not().And(obs.unmask(0, False).gt(0)))
        permanent = wc.eq(3)
        flood = post_water.And(pre_water.Not()).And(permanent.Not()).updateMask(known).updateMask(county)
    else:
        flood = empty
    outputs = {}
    for name, image in [('pre_water', pre_water), ('post_water', post_water), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image.rename(name), name)
    result = {'status': 'OK' if both_ok else 'NO_BIMODAL_TILE',
              'pre': results['pre'], 'post': results['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
