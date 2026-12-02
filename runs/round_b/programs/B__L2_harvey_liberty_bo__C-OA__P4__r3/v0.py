import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    bins = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(bins)]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi]
    cutoff = float(payload['bmax_cutoff'])

    def scores(counts):
        total = math.fsum(counts)
        if total <= 0 or sum(c > 0 for c in counts) < 2:
            return []
        shares = [c / total for c in counts]
        mean = math.fsum(p * x for p, x in zip(shares, centres))
        variance = math.fsum(p * (x - mean) ** 2 for p, x in zip(shares, centres))
        answer = []
        for s in candidates:
            p0 = math.fsum(shares[:s + 1])
            p1 = math.fsum(shares[s + 1:])
            if p0 <= 0 or p1 <= 0:
                continue
            m0 = math.fsum(shares[i] * centres[i] for i in range(s + 1)) / p0
            m1 = math.fsum(shares[i] * centres[i] for i in range(s + 1, bins)) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            answer.append((s, float(eta)))
        return answer

    tile_counts = [[float(c) for c in tile['counts']] for tile in payload['tiles']]
    bmax = []
    selected = []
    for index, (tile, counts) in enumerate(zip(payload['tiles'], tile_counts)):
        values = scores(counts) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else []
        value = max((eta for _, eta in values), default=None)
        bmax.append(value)
        if value is not None and value > cutoff:
            selected.append(int(index))
    result = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return result
    pooled = [math.fsum(tile_counts[t][b] for t in selected) for b in range(bins)]
    values = scores(pooled)
    maximum = max(eta for _, eta in values)
    split, criterion = next((s, eta) for s, eta in values if eta >= maximum - 1e-12)
    result.update(status='OK', split_index=int(split), threshold=float(edges[split + 1]),
                  criterion=float(criterion))
    return result


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    pre = ee.Image(task['pre_id']).select('VV').rename('pre').updateMask(county)
    post = ee.Image(task['post_id']).select('VV').rename('post').updateMask(county)
    images = pre.addBands(post)
    hist = task['histogram']
    low, high, nbins = hist['min'], hist['max'], hist['bins']
    edges = [low + (high - low) * i / nbins for i in range(nbins + 1)]
    reducer = ee.Reducer.fixedHistogram(low, high, nbins, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    transform = task['window_transform']
    a, b, c, d, e, f = transform
    projection = ee.Projection(task['crs'])
    tile_size = task['tile_size']
    rectangles = []
    pixel_counts = []
    for row in range(0, task['height'], tile_size):
        for col in range(0, task['width'], tile_size):
            row_end = min(row + tile_size, task['height'])
            col_end = min(col + tile_size, task['width'])
            points = [(a * x + b * y + c, d * x + e * y + f)
                      for x in (col, col_end) for y in (row, row_end)]
            coords = [min(p[0] for p in points), min(p[1] for p in points),
                      max(p[0] for p in points), max(p[1] for p in points)]
            rectangles.append(ee.Geometry.Rectangle(coords, proj=projection, geodesic=False))
            pixel_counts.append((row_end - row) * (col_end - col))
    reductions = []
    for offset in range(0, len(rectangles), 8):
        batch = [images.reduceRegion(reducer=reducer, geometry=rect,
                                    crs=task['crs'], crsTransform=transform,
                                    maxPixels=task['max_pixels'], tileScale=task['tile_scale'],
                                    bestEffort=False)
                 for rect in rectangles[offset:offset + 8]]
        reductions.extend(ee.List(batch).getInfo())

    def parse_counts(raw):
        if raw is None or raw == []:
            return [0] * nbins
        if not isinstance(raw, list) or len(raw) != nbins:
            raise ValueError('Malformed histogram size')
        counts = []
        for i, pair in enumerate(raw):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('Malformed histogram row')
            edge, count = pair
            if not isinstance(edge, (float, int)) or not math.isfinite(edge) or abs(edge - edges[i]) > 1e-10:
                raise ValueError('Malformed histogram edge')
            if not isinstance(count, (float, int)) or not math.isfinite(count) or count < 0:
                raise ValueError('Malformed histogram count')
            counts.append(int(count) if float(count).is_integer() else float(count))
        return counts

    dates = {}
    for name in ('pre', 'post'):
        tiles = []
        for record, total_pixels in zip(reductions, pixel_counts):
            raw_valid = record.get(name + '_count')
            raw_valid = 0 if raw_valid is None else raw_valid
            if not isinstance(raw_valid, (int, float)) or not math.isfinite(raw_valid) or int(raw_valid) != raw_valid:
                raise ValueError('Malformed valid-pixel count')
            valid = int(raw_valid)
            if valid < 0 or valid > total_pixels:
                raise ValueError('Invalid valid-pixel count')
            tiles.append({'counts': parse_counts(record.get(name + '_histogram')),
                          'valid_pixels': valid, 'tile_pixels': total_pixels})
        result = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                            'bmax_cutoff': task['bmax_cutoff'],
                            'threshold_range': task['threshold_range']})
        result['tile_valid_pixels'] = [tile['valid_pixels'] for tile in tiles]
        result['pooled_histogram_counts'] = [
            sum(tiles[t]['counts'][i] for t in result['selected_tiles'])
            for i in range(nbins)]
        dates[name] = result

    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    pre_water = pre.lt(dates['pre']['threshold']) if dates['pre']['status'] == 'OK' else empty
    post_water = post.lt(dates['post']['threshold']) if dates['post']['status'] == 'OK' else empty
    both_ok = all(dates[name]['status'] == 'OK' for name in ('pre', 'post'))
    if both_ok:
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        filled = wc.unmask(0, False)
        wc_present = wc.mask().unmask(0, False).gt(0)
        known = (filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3))
                 .Or(wc_present.Not().And(obs.unmask(0, False).gt(0))))
        permanent = filled.eq(3)
        flood = post_water.And(pre_water.Not()).And(permanent.Not()).updateMask(known).updateMask(county)
    else:
        flood = empty
    outputs = {}
    for name, image in [('pre_water', pre_water), ('post_water', post_water), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image.rename(name), name)
    result = {'status': 'OK' if both_ok else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
