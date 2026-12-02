import json
import math


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    centers = [(a + b) / 2.0 for a, b in zip(edges[:-1], edges[1:])]
    n = len(centers)
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(n - 1) if lo <= edges[s + 1] <= hi]

    def scores(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        total = math.fsum(counts)
        mean = math.fsum(c * x for c, x in zip(counts, centers)) / total
        variance = math.fsum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
        result = []
        for s in candidates:
            w0 = math.fsum(counts[:s + 1])
            w1 = math.fsum(counts[s + 1:])
            if w0 <= 0 or w1 <= 0:
                continue
            m0 = math.fsum(c * x for c, x in zip(counts[:s + 1], centers[:s + 1])) / w0
            m1 = math.fsum(c * x for c, x in zip(counts[s + 1:], centers[s + 1:])) / w1
            eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance
            result.append((s, float(eta)))
        return result

    bmax = []
    selected = []
    for i, tile in enumerate(payload['tiles']):
        vals = scores(tile['counts']) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else []
        value = max((v for s, v in vals), default=None)
        bmax.append(value)
        if value is not None and value > payload['bmax_cutoff']:
            selected.append(i)
    result = dict(status='NO_BIMODAL_TILE', tile_bmax=bmax, selected_tiles=selected,
                  split_index=None, threshold=None, criterion=None)
    if not selected:
        return result
    pooled = [math.fsum(payload['tiles'][i]['counts'][b] for i in selected) for b in range(n)]
    vals = scores(pooled)
    maximum = max(v for s, v in vals)
    s, value = next((s, v) for s, v in vals if v >= maximum - 1e-12)
    result.update(status='OK', split_index=int(s), threshold=float(edges[s + 1]), criterion=float(value))
    return result


def main():
    import ee
    import runner_io_main

    with open('task.json', encoding='utf-8') as f:
        task = json.load(f)
    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county = inputs['county_mask']
        wc = inputs['jrc_waterclass']
        obs = inputs['jrc_valid_obs']
    else:
        county, wc, obs = inputs

    crs = task['crs']
    transform = task['window_transform']
    projection = ee.Projection(crs)
    a, b, c, d, e, f = transform
    size = task['tile_size']
    h = task['histogram']
    bins = h['bins']
    edges = [h['min'] + i * (h['max'] - h['min']) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(h['min'], h['max'], bins, False).unweighted().combine(
        reducer2=ee.Reducer.count(), sharedInputs=True)
    regions = []
    tile_sizes = []
    for row in range(0, task['height'], size):
        for col in range(0, task['width'], size):
            r2 = min(row + size, task['height'])
            c2 = min(col + size, task['width'])
            points = [(a * cc + b * rr + c, d * cc + e * rr + f)
                      for rr, cc in [(row, col), (row, c2), (r2, col), (r2, c2)]]
            xs, ys = zip(*points)
            regions.append(ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                                 proj=projection, geodesic=False))
            tile_sizes.append((r2 - row) * (c2 - col))

    def parse_hist(raw):
        if raw is None or raw == []:
            return [0] * bins
        if not isinstance(raw, list) or len(raw) != bins:
            raise ValueError('Malformed histogram')
        counts = []
        for k, entry in enumerate(raw):
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError('Malformed histogram row')
            left, count = entry
            if not math.isfinite(left) or abs(left - edges[k]) > 1e-10:
                raise ValueError('Malformed histogram edge')
            if not math.isfinite(count) or count < 0:
                raise ValueError('Malformed histogram count')
            counts.append(int(count) if count == int(count) else float(count))
        return counts

    dates = {}
    water = {}
    for label in ['pre', 'post']:
        vv = ee.Image(task[label + '_id']).select('VV').rename('vv').updateMask(county)
        reductions = []
        for start in range(0, len(regions), 8):
            batch = []
            for region in regions[start:start + 8]:
                batch.append(vv.reduceRegion(reducer=reducer, geometry=region, crs=crs,
                                             crsTransform=transform, maxPixels=task['max_pixels'],
                                             tileScale=task['tile_scale'], bestEffort=False))
            reductions.extend(ee.List(batch).getInfo())
        tiles = []
        for idx, reduction in enumerate(reductions):
            reduction = reduction or {}
            count = reduction.get('vv_count')
            count = 0 if count is None else count
            if int(count) != count or count < 0 or count > tile_sizes[idx]:
                raise ValueError('Invalid validity count')
            tiles.append(dict(counts=parse_hist(reduction.get('vv_histogram')),
                              valid_pixels=int(count), tile_pixels=tile_sizes[idx]))
        outcome = bmax_otsu(dict(bin_edges=edges, tiles=tiles,
                                  bmax_cutoff=task['bmax_cutoff'],
                                  threshold_range=task['threshold_range']))
        pooled = [sum(tiles[i]['counts'][k] for i in outcome['selected_tiles']) for k in range(bins)]
        dates[label] = dict(outcome,
                            tile_valid_pixels=[t['valid_pixels'] for t in tiles],
                            pooled_histogram_counts=pooled)
        if outcome['status'] == 'OK':
            water[label] = vv.lt(outcome['threshold']).rename(label + '_water')
        else:
            water[label] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(label + '_water')

    known = wc.unmask(0, False).gte(1).And(wc.unmask(0, False).lte(3)).Or(
        wc.mask().unmask(0, False).eq(0).And(obs.unmask(0, False).gt(0)))
    permanent = wc.unmask(0, False).eq(3)
    both_ok = all(dates[label]['status'] == 'OK' for label in ['pre', 'post'])
    if both_ok:
        flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county).rename('flood')
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
    outputs = {}
    outputs['pre_water'] = runner_io_main.save_raster(water['pre'], 'pre_water')
    outputs['post_water'] = runner_io_main.save_raster(water['post'], 'post_water')
    outputs['flood'] = runner_io_main.save_raster(flood, 'flood')
    result = dict(status='OK' if both_ok else 'NO_BIMODAL_TILE', pre=dates['pre'], post=dates['post'], outputs=outputs)
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
