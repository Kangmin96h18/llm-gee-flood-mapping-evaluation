import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(edges) - 1)]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(len(centers) - 1) if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        total = math.fsum(counts)
        mean = math.fsum(c * x for c, x in zip(counts, centers)) / total
        variance = math.fsum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
        weighted = [c * x for c, x in zip(counts, centers)]
        values = []
        for s in candidates:
            n0 = math.fsum(counts[:s + 1])
            n1 = math.fsum(counts[s + 1:])
            if n0 == 0 or n1 == 0:
                continue
            m0 = math.fsum(weighted[:s + 1]) / n0
            m1 = math.fsum(weighted[s + 1:]) / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    tiles = payload['tiles']
    tile_bmax = []
    selected = []
    for i, tile in enumerate(tiles):
        maximum = None
        if 2 * tile['valid_pixels'] >= tile['tile_pixels']:
            values = criteria([float(c) for c in tile['counts']])
            if values:
                maximum = max(value for _, value in values)
        tile_bmax.append(maximum)
        if maximum is not None and maximum > payload['bmax_cutoff']:
            selected.append(int(i))
    result = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return result
    pooled = [math.fsum(float(tiles[i]['counts'][b]) for i in selected)
              for b in range(len(centers))]
    values = criteria(pooled)
    maximum = max(value for _, value in values)
    split, criterion = next((s, value) for s, value in values if value >= maximum - 1e-12)
    result.update(status='OK', split_index=int(split), threshold=float(edges[split + 1]),
                  criterion=float(criterion))
    return result


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError('Malformed nonempty histogram')
    counts = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('Malformed histogram row')
        left, count = pair
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
            raise ValueError('Unexpected histogram bin edge')
        if not math.isfinite(count) or count < 0 or int(count) != count:
            raise ValueError('Invalid unweighted histogram count')
        counts.append(int(count))
    return counts


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    projection = ee.Projection(cfg['crs'])
    size = cfg['tile_size']
    rectangles = []
    for row in range(0, cfg['height'], size):
        for col in range(0, cfg['width'], size):
            corners = [(tr[0] * c + tr[1] * r + tr[2],
                        tr[3] * c + tr[4] * r + tr[5])
                       for c, r in ((col, row), (col + size, row),
                                    (col, row + size), (col + size, row + size))]
            xs, ys = zip(*corners)
            rectangles.append(ee.Geometry.Rectangle(
                [min(xs), min(ys), max(xs), max(ys)], proj=projection, geodesic=False))
    hist_cfg = cfg['histogram']
    edges = [hist_cfg['min'] + i * (hist_cfg['max'] - hist_cfg['min']) / hist_cfg['bins']
             for i in range(hist_cfg['bins'] + 1)]
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    dates, water = {}, {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        tiles = []
        for start in range(0, len(rectangles), 8):
            reductions = []
            for rectangle in rectangles[start:start + 8]:
                reductions.append(image.reduceRegion(
                    reducer=reducer, geometry=rectangle, crs=cfg['crs'],
                    crsTransform=tr, maxPixels=cfg['max_pixels'],
                    tileScale=cfg['tile_scale'], bestEffort=False))
            for raw in ee.List(reductions).getInfo():
                valid = raw.get('VV_count')
                valid = 0 if valid is None else valid
                if not math.isfinite(valid) or int(valid) != valid or not 0 <= valid <= size * size:
                    raise ValueError('Invalid valid-pixel count')
                counts = parse_histogram(raw.get('VV_histogram'), edges)
                tiles.append({'counts': counts, 'valid_pixels': int(valid),
                              'tile_pixels': int(size * size)})
        calculated = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                                'bmax_cutoff': cfg['bmax_cutoff'],
                                'threshold_range': cfg['threshold_range']})
        pooled = [sum(tiles[i]['counts'][b] for i in calculated['selected_tiles'])
                  for b in range(len(edges) - 1)]
        dates[date] = dict(calculated)
        dates[date]['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        dates[date]['pooled_histogram_counts'] = pooled
        if calculated['status'] == 'OK':
            water[date] = image.lt(calculated['threshold']).rename(date + '_water')
        else:
            water[date] = image.multiply(0).updateMask(ee.Image.constant(0)).rename(date + '_water')
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    present = wc.mask().unmask(0, False).gt(0)
    values = wc.unmask(0, False)
    known = (values.eq(1).Or(values.eq(2)).Or(values.eq(3))
             .Or(present.Not().And(obs.gt(0).unmask(0, False))))
    permanent = values.eq(3)
    flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county).rename('flood'))
    images = {'pre_water': water['pre'], 'post_water': water['post'], 'flood': flood}
    outputs = {}
    for name in ('pre_water', 'post_water', 'flood'):
        receipt = rio.save_raster(images[name], name)
        if not isinstance(receipt, dict) or receipt.get('status') != 'completed':
            raise RuntimeError('Raster export did not complete: ' + name)
        outputs[name] = receipt
    result = {'status': 'OK' if all(d['status'] == 'OK' for d in dates.values()) else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
