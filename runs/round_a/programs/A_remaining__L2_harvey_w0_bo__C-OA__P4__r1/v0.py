import json
import math
import ee
import runner_io_main


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    n = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n)]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(n - 1) if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(v > 0 for v in counts) < 2:
            return []
        total = math.fsum(counts)
        if total <= 0:
            return []
        p = [v / total for v in counts]
        mean = math.fsum(w * x for w, x in zip(p, centers))
        variance = math.fsum(w * (x - mean) ** 2 for w, x in zip(p, centers))
        values = []
        for s in candidates:
            p0 = math.fsum(p[:s + 1])
            p1 = math.fsum(p[s + 1:])
            if p0 <= 0 or p1 <= 0:
                continue
            m0 = math.fsum(p[i] * centers[i] for i in range(s + 1)) / p0
            m1 = math.fsum(p[i] * centers[i] for i in range(s + 1, n)) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    bmax = []
    selected = []
    for k, tile in enumerate(payload['tiles']):
        values = criteria(tile['counts']) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else []
        value = max((v for _, v in values), default=None)
        bmax.append(value)
        if value is not None and value > payload['bmax_cutoff']:
            selected.append(k)
    result = dict(status='NO_BIMODAL_TILE', tile_bmax=bmax, selected_tiles=selected,
                  split_index=None, threshold=None, criterion=None)
    if not selected:
        return result
    pooled = [math.fsum(payload['tiles'][k]['counts'][i] for k in selected) for i in range(n)]
    values = criteria(pooled)
    maximum = max(v for _, v in values)
    split, value = next((s, v) for s, v in values if v >= maximum - 1e-12)
    result.update(status='OK', split_index=int(split), threshold=float(edges[split + 1]), criterion=float(value))
    return result


def main():
    with open('task.json', encoding='utf-8') as f:
        task = json.load(f)
    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county = inputs['county_mask']
        waterclass = inputs['jrc_waterclass']
        valid_obs = inputs['jrc_valid_obs']
    else:
        county, waterclass, valid_obs = inputs
    crs = task['crs']
    transform = task['window_transform']
    projection = ee.Projection(crs)
    tile_size = task['tile_size']
    hspec = task['histogram']
    bins = hspec['bins']
    edges = [hspec['min'] + i * (hspec['max'] - hspec['min']) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(hspec['min'], hspec['max'], bins, False).unweighted().combine(reducer2=ee.Reducer.count(), sharedInputs=True)

    def rectangle(row, col, height, width):
        a, b, c, d, e, f = transform
        corners = [(a * x + b * y + c, d * x + e * y + f)
                   for x, y in ((col, row), (col + width, row), (col, row + height), (col + width, row + height))]
        return ee.Geometry.Rectangle([min(p[0] for p in corners), min(p[1] for p in corners),
                                      max(p[0] for p in corners), max(p[1] for p in corners)],
                                     proj=projection, geodesic=False)

    regions = [rectangle(row, col, tile_size, tile_size)
               for row in range(0, task['height'], tile_size)
               for col in range(0, task['width'], tile_size)]

    def parse_hist(raw):
        if raw is None or raw == []:
            return [0] * bins
        if not isinstance(raw, list) or len(raw) != bins:
            raise ValueError('Malformed histogram shape')
        counts = []
        for i, item in enumerate(raw):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError('Malformed histogram row')
            edge, value = item
            if not isinstance(edge, (int, float)) or not math.isfinite(edge) or abs(edge - edges[i]) > 1e-10:
                raise ValueError('Malformed histogram edge')
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Malformed histogram count')
            counts.append(int(value) if value == int(value) else float(value))
        return counts

    def process(scene_id):
        vv = ee.Image(scene_id).select('VV').rename('vv').updateMask(county)
        tiles = []
        for start in range(0, len(regions), 8):
            requests = [vv.reduceRegion(reducer=reducer, geometry=region, crs=crs,
                                       crsTransform=transform, maxPixels=task['max_pixels'],
                                       tileScale=task['tile_scale'], bestEffort=False)
                        for region in regions[start:start + 8]]
            results = ee.List(requests).getInfo()
            for reduction in results:
                count = reduction.get('vv_count')
                if count is None:
                    count = 0
                if not isinstance(count, (int, float)) or not math.isfinite(count) or count != int(count):
                    raise ValueError('Invalid valid-pixel count')
                tiles.append(dict(counts=parse_hist(reduction.get('vv_histogram')),
                                  valid_pixels=int(count), tile_pixels=tile_size * tile_size))
        outcome = bmax_otsu(dict(bin_edges=edges, tiles=tiles,
                                bmax_cutoff=task['bmax_cutoff'], threshold_range=task['threshold_range']))
        pooled = [sum(tiles[k]['counts'][i] for k in outcome['selected_tiles']) for i in range(bins)]
        record = dict(outcome)
        record['tile_valid_pixels'] = [tile['valid_pixels'] for tile in tiles]
        record['pooled_histogram_counts'] = pooled
        if outcome['status'] == 'OK':
            image = vv.lt(outcome['threshold']).rename('water')
        else:
            image = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('water')
        return record, image

    pre, pre_water = process(task['pre_id'])
    post, post_water = process(task['post_id'])
    if pre['status'] == 'OK' and post['status'] == 'OK':
        wc = waterclass.unmask(0, False)
        observed = valid_obs.unmask(0, False).gt(0)
        missing_wc = waterclass.mask().unmask(0, False).Not()
        known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(missing_wc.And(observed))
        permanent = wc.eq(3)
        flood = post_water.And(pre_water.Not()).And(permanent.Not()).updateMask(known).updateMask(county).rename('flood')
        status = 'OK'
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')
        status = 'NO_BIMODAL_TILE'
    outputs = {}
    for name, image in [('pre_water', pre_water), ('post_water', post_water), ('flood', flood)]:
        outputs[name] = runner_io_main.save_raster(image, name)
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(dict(status=status, pre=pre, post=post, outputs=outputs), f, allow_nan=False, ensure_ascii=False)


if __name__ == '__main__':
    main()
