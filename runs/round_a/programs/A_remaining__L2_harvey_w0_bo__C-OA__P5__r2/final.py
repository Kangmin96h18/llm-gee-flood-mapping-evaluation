import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    centers = [a / 2.0 + b / 2.0 for a, b in zip(edges[:-1], edges[1:])]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(len(centers) - 1) if lo <= edges[s + 1] <= hi]

    def scores(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        maximum = max(counts)
        weights = [float(c / maximum) for c in counts]
        total = math.fsum(weights)
        probabilities = [w / total for w in weights]
        mean = math.fsum(p * x for p, x in zip(probabilities, centers))
        variance = math.fsum(p * (x - mean) ** 2 for p, x in zip(probabilities, centers))
        result = []
        for s in candidates:
            p0 = math.fsum(probabilities[:s + 1])
            p1 = math.fsum(probabilities[s + 1:])
            if p0 <= 0 or p1 <= 0:
                continue
            m0 = math.fsum(p * x for p, x in zip(probabilities[:s + 1], centers[:s + 1])) / p0
            m1 = math.fsum(p * x for p, x in zip(probabilities[s + 1:], centers[s + 1:])) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            result.append((s, float(eta)))
        return result

    bmax = []
    selected = []
    for i, tile in enumerate(payload['tiles']):
        values = scores(tile['counts']) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else []
        best = max((v for s, v in values), default=None)
        bmax.append(best)
        if best is not None and best > payload['bmax_cutoff']:
            selected.append(i)
    answer = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return answer
    pooled = [math.fsum(payload['tiles'][i]['counts'][b] for i in selected)
              for b in range(len(centers))]
    values = scores(pooled)
    maximum = max(v for s, v in values)
    split, criterion = next((s, v) for s, v in values if v >= maximum - 1e-12)
    answer.update(status='OK', split_index=int(split), threshold=float(edges[split + 1]),
                  criterion=float(criterion))
    return answer


def rectangle(ee, cfg, row, col, rows, cols):
    a, b, c, d, e, f = cfg['window_transform']
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x, y in ((col, row), (col + cols, row),
                            (col, row + rows), (col + cols, row + rows))]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def decode_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed fixed histogram')
    counts = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError('Malformed histogram row')
        left, count = entry
        if (not math.isfinite(left) or abs(left - edges[i]) > 1e-9
                or not math.isfinite(count) or count < 0 or int(count) != count):
            raise ValueError('Invalid fixed histogram value')
        counts.append(int(count))
    return counts


def analyse(ee, image, cfg, edges):
    size = cfg['tile_size']
    rows = cfg['height'] // size
    cols = cfg['width'] // size
    reducer = ee.Reducer.fixedHistogram(cfg['histogram']['min'], cfg['histogram']['max'],
                                       cfg['histogram']['bins'], False).unweighted().combine(
                                           reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    tiles = []
    for start in range(0, rows * cols, 8):
        reductions = []
        for idx in range(start, min(start + 8, rows * cols)):
            geometry = rectangle(ee, cfg, (idx // cols) * size, (idx % cols) * size, size, size)
            reductions.append(image.reduceRegion(
                reducer=reducer, geometry=geometry, crs=cfg['crs'],
                crsTransform=cfg['window_transform'], maxPixels=cfg['max_pixels'],
                tileScale=cfg['tile_scale'], bestEffort=False))
        values = ee.List(reductions).getInfo()
        for raw in values:
            valid = raw.get('VV_count')
            valid = 0 if valid is None else valid
            if int(valid) != valid or not 0 <= valid <= size * size:
                raise ValueError('Invalid count')
            tiles.append({'counts': decode_histogram(raw.get('VV_histogram'), edges),
                          'valid_pixels': int(valid), 'tile_pixels': size * size})
    answer = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                        'bmax_cutoff': cfg['bmax_cutoff'],
                        'threshold_range': cfg['threshold_range']})
    answer['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
    answer['pooled_histogram_counts'] = [sum(tiles[i]['counts'][b] for i in answer['selected_tiles'])
                                         for b in range(len(edges) - 1)]
    if answer['status'] == 'OK':
        water = image.lt(answer['threshold'])
    else:
        water = image.multiply(0).updateMask(ee.Image.constant(0))
    return answer, water


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    h = cfg['histogram']
    edges = [h['min'] + i * (h['max'] - h['min']) / h['bins'] for i in range(h['bins'] + 1)]
    dates, water = {}, {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        dates[date], water[date] = analyse(ee, image, cfg, edges)
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    known_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    missing_class = wc.mask().unmask(0, False).Not()
    observed = obs.gt(0).unmask(0, False)
    known = known_class.Or(missing_class.And(observed))
    permanent = wc.eq(3).unmask(0, False)
    flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known).updateMask(county)
    outputs = {}
    for name, image in [('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)]:
        receipt = rio.save_raster(image.rename(name), name)
        outputs[name] = receipt
        if isinstance(receipt, dict) and receipt.get('status') not in (None, 'completed'):
            raise RuntimeError('Export did not complete: ' + name)
    result = {'status': 'OK' if all(dates[d]['status'] == 'OK' for d in ('pre', 'post')) else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
