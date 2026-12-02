import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(x) for x in payload['bin_edges']]
    centers = [(a + b) / 2.0 for a, b in zip(edges[:-1], edges[1:])]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(len(centers) - 1) if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        total = math.fsum(counts)
        mean = math.fsum(c * x for c, x in zip(counts, centers)) / total
        variance = math.fsum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
        values = []
        for s in candidates:
            n0 = math.fsum(counts[:s + 1])
            n1 = math.fsum(counts[s + 1:])
            if n0 <= 0 or n1 <= 0:
                continue
            m0 = math.fsum(c * x for c, x in zip(counts[:s + 1], centers[:s + 1])) / n0
            m1 = math.fsum(c * x for c, x in zip(counts[s + 1:], centers[s + 1:])) / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    maxima = []
    selected = []
    pooled = [0.0] * len(centers)
    for i, tile in enumerate(payload['tiles']):
        maximum = None
        if 2 * tile['valid_pixels'] >= tile['tile_pixels']:
            vals = criteria(tile['counts'])
            if vals:
                maximum = max(v for _, v in vals)
        maxima.append(maximum)
        if maximum is not None and maximum > payload['bmax_cutoff']:
            selected.append(i)
            pooled = [a + b for a, b in zip(pooled, tile['counts'])]
    if not selected:
        return dict(status='NO_BIMODAL_TILE', tile_bmax=maxima, selected_tiles=[],
                    split_index=None, threshold=None, criterion=None)
    vals = criteria(pooled)
    maximum = max(v for _, v in vals)
    split, criterion = next((s, v) for s, v in vals if v >= maximum - 1e-12)
    return dict(status='OK', tile_bmax=maxima, selected_tiles=selected,
                split_index=int(split), threshold=float(edges[split + 1]), criterion=float(criterion))


def main():
    import runner_io_s24
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_s24.get_inputs()
    import ee
    county = inputs['county_mask']
    transform = task['window_transform']
    projection = ee.Projection(task['crs'])
    width, height = task['width'], task['height']
    offsets = task['window_offsets_in_parent']
    # The supplied affine is already local to this window.
    if not isinstance(offsets['row'], int) or not isinstance(offsets['col'], int):
        raise ValueError('Invalid parent offsets')
    size = task['tile_size']
    hist = task['histogram']
    bins = hist['bins']
    edges = [hist['min'] + i * (hist['max'] - hist['min']) / bins for i in range(bins + 1)]

    def rectangle(r0, c0, r1, c1):
        a, b, c, d, e, f = transform
        corners = [(a * col + b * row + c, d * col + e * row + f)
                   for row, col in ((r0, c0), (r0, c1), (r1, c0), (r1, c1))]
        xs, ys = zip(*corners)
        return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                     proj=projection, geodesic=False)

    blocks = [(r, c, min(r + size, height), min(c + size, width))
              for r in range(0, height, size) for c in range(0, width, size)]
    reducer = (ee.Reducer.fixedHistogram(hist['min'], hist['max'], bins, False).unweighted()
               .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
               .setOutputs(['histogram', 'valid_pixels']))

    def parse_histogram(raw):
        if raw is None or raw == []:
            return [0] * bins
        if not isinstance(raw, list) or len(raw) != bins:
            raise ValueError('Malformed histogram')
        counts = []
        for i, row in enumerate(raw):
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError('Malformed histogram row')
            left, count = row
            if not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
                raise ValueError('Malformed histogram edges')
            if not math.isfinite(count) or count < 0 or int(count) != count:
                raise ValueError('Malformed histogram count')
            counts.append(int(count))
        return counts

    vv_images = {}
    results = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV').updateMask(county)
        vv_images[date] = vv
        reductions = []
        for r0, c0, r1, c1 in blocks:
            reduction = vv.reduceRegion(
                reducer=reducer, geometry=rectangle(r0, c0, r1, c1),
                crs=task['crs'], crsTransform=transform,
                maxPixels=task['max_pixels'], tileScale=task['tile_scale'], bestEffort=False)
            reductions.append(ee.Dictionary({'histogram': reduction.get('VV_histogram'),
                                             'valid_pixels': reduction.get('VV_valid_pixels')}))
        raw_tiles = []
        # Bound server-side aggregation concurrency while retaining row-major order.
        for start in range(0, len(reductions), 4):
            raw_tiles.extend(ee.List(reductions[start:start + 4]).getInfo())
        tiles = []
        for raw, block in zip(raw_tiles, blocks):
            valid = raw.get('valid_pixels')
            valid = 0 if valid is None else valid
            if not math.isfinite(valid) or int(valid) != valid:
                raise ValueError('Invalid valid pixel count')
            r0, c0, r1, c1 = block
            tiles.append({'counts': parse_histogram(raw.get('histogram')),
                          'valid_pixels': int(valid), 'tile_pixels': (r1 - r0) * (c1 - c0)})
        result = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                            'bmax_cutoff': task['bmax_cutoff'],
                            'threshold_range': task['threshold_range']})
        result['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        result['pooled_histogram_counts'] = [sum(tiles[i]['counts'][b] for i in result['selected_tiles'])
                                             for b in range(bins)]
        results[date] = result

    water = {}
    for date in ('pre', 'post'):
        if results[date]['status'] == 'OK':
            water[date] = vv_images[date].lt(results[date]['threshold']).rename(date + '_water')
        else:
            water[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(date + '_water')
    both_ok = all(results[d]['status'] == 'OK' for d in ('pre', 'post'))
    if both_ok:
        wc_raw = inputs['jrc_waterclass']
        wc = wc_raw.unmask(0, False)
        wc_mask = wc_raw.mask().unmask(0, False).gt(0)
        observed = inputs['jrc_valid_obs'].unmask(0, False).gt(0)
        known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(wc_mask.Not().And(observed))
        permanent = wc.eq(3)
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename('flood'))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    outputs = {}
    for name, image in [('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image, name)
    result = {'status': 'OK' if both_ok else 'NO_BIMODAL_TILE',
              'pre': results['pre'], 'post': results['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
