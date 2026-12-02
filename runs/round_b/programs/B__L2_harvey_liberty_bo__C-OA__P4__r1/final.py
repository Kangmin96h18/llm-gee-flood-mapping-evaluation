import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    bins = len(edges) - 1
    centers = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(bins)]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi]
    tiles = payload['tiles']
    cutoff = float(payload['bmax_cutoff'])

    def criteria(counts):
        positive = sum(v > 0 for v in counts)
        if positive < 2 or not candidates:
            return []
        # Scaling the weights has no effect on the population statistics.
        largest = max(counts)
        weights = [float(v / largest) for v in counts]
        total = math.fsum(weights)
        probabilities = [w / total for w in weights]
        mean = math.fsum(p * x for p, x in zip(probabilities, centers))
        variance = math.fsum(p * (x - mean) ** 2 for p, x in zip(probabilities, centers))
        values = []
        for s in candidates:
            w0 = math.fsum(weights[:s + 1])
            w1 = math.fsum(weights[s + 1:])
            if w0 == 0 or w1 == 0:
                continue
            m0 = math.fsum(weights[i] * centers[i] for i in range(s + 1)) / w0
            m1 = math.fsum(weights[i] * centers[i] for i in range(s + 1, bins)) / w1
            eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    bmax = []
    for tile in tiles:
        if 2 * tile['valid_pixels'] < tile['tile_pixels']:
            bmax.append(None)
        else:
            values = criteria(tile['counts'])
            bmax.append(max(v for _, v in values) if values else None)
    selected = [i for i, v in enumerate(bmax) if v is not None and v > cutoff]
    result = dict(status='NO_BIMODAL_TILE', tile_bmax=bmax, selected_tiles=selected,
                  split_index=None, threshold=None, criterion=None)
    if not selected:
        return result
    pooled = [math.fsum(tiles[t]['counts'][i] for t in selected) for i in range(bins)]
    values = criteria(pooled)
    best = max(v for _, v in values)
    split, criterion = next((s, v) for s, v in values if v >= best - 1e-12)
    result.update(status='OK', split_index=int(split), threshold=float(edges[split + 1]),
                  criterion=float(criterion))
    return result


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    crs = task['crs']
    transform = task['window_transform']
    projection = ee.Projection(crs)
    hist = task['histogram']
    n = int(hist['bins'])
    edges = [hist['min'] + (hist['max'] - hist['min']) * i / n for i in range(n + 1)]
    tile_size = int(task['tile_size'])
    width, height = int(task['width']), int(task['height'])
    a, b, c, d, e, f = transform

    def rectangle(row, col, rows, cols):
        corners = [(a * x + b * y + c, d * x + e * y + f)
                   for x in (col, col + cols) for y in (row, row + rows)]
        return ee.Geometry.Rectangle([min(x for x, y in corners), min(y for x, y in corners),
                                      max(x for x, y in corners), max(y for x, y in corners)],
                                     proj=projection, geodesic=False)

    regions = [rectangle(row, col, min(tile_size, height - row), min(tile_size, width - col))
               for row in range(0, height, tile_size) for col in range(0, width, tile_size)]
    reducer = ee.Reducer.fixedHistogram(hist['min'], hist['max'], n, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)

    def parse_hist(raw):
        if raw is None or raw == []:
            return [0] * n
        if not isinstance(raw, list) or len(raw) != n:
            raise ValueError('Malformed nonempty histogram')
        counts = []
        for i, row in enumerate(raw):
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError('Malformed histogram row')
            left, count = row
            if not math.isfinite(left) or abs(left - edges[i]) > 1e-9:
                raise ValueError('Histogram edge mismatch')
            if not math.isfinite(count) or count < 0:
                raise ValueError('Invalid histogram count')
            counts.append(int(count) if float(count).is_integer() else float(count))
        return counts

    def date_result(image):
        records = []
        for start in range(0, len(regions), 8):
            pending = []
            for region in regions[start:start + 8]:
                pending.append(image.reduceRegion(
                    reducer=reducer, geometry=region, crs=crs, crsTransform=transform,
                    maxPixels=task['max_pixels'], tileScale=task['tile_scale'], bestEffort=False))
            records.extend(ee.List(pending).getInfo())
        tiles = []
        for record in records:
            record = record or {}
            valid = record.get('VV_count', 0)
            valid = 0 if valid is None else valid
            if not math.isfinite(valid) or int(valid) != valid:
                raise ValueError('Noninteger valid count')
            tiles.append({'counts': parse_hist(record.get('VV_histogram')),
                          'valid_pixels': int(valid), 'tile_pixels': tile_size * tile_size})
        result = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                            'bmax_cutoff': task['bmax_cutoff'],
                            'threshold_range': task['threshold_range']})
        pooled = [sum(tiles[t]['counts'][i] for t in result['selected_tiles']) for i in range(n)]
        return {'status': result['status'],
                'tile_valid_pixels': [t['valid_pixels'] for t in tiles],
                'tile_bmax': result['tile_bmax'], 'selected_tiles': result['selected_tiles'],
                'split_index': result['split_index'], 'threshold': result['threshold'],
                'criterion': result['criterion'], 'pooled_histogram_counts': pooled}

    pre_vv = ee.Image(task['pre_id']).select('VV').updateMask(county)
    post_vv = ee.Image(task['post_id']).select('VV').updateMask(county)
    pre = date_result(pre_vv)
    post = date_result(post_vv)
    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('water')
    pre_water = pre_vv.lt(pre['threshold']).rename('water') if pre['status'] == 'OK' else empty
    post_water = post_vv.lt(post['threshold']).rename('water') if post['status'] == 'OK' else empty
    if pre['status'] == 'OK' and post['status'] == 'OK':
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
        filled = wc.unmask(0, sameFootprint=False)
        present = wc.mask().unmask(0, sameFootprint=False).gt(0)
        known_class = filled.eq(1).Or(filled.eq(2)).Or(filled.eq(3))
        known = known_class.Or(present.Not().And(obs.unmask(0, sameFootprint=False).gt(0)))
        permanent = filled.eq(3)
        flood = post_water.And(pre_water.Not()).And(permanent.Not()).updateMask(known).updateMask(county)
    else:
        flood = empty
    outputs = {}
    for name, image in [('pre_water', pre_water), ('post_water', post_water), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image, name)
    status = 'OK' if pre['status'] == 'OK' and post['status'] == 'OK' else 'NO_BIMODAL_TILE'
    result = {'status': status, 'pre': pre, 'post': post, 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
