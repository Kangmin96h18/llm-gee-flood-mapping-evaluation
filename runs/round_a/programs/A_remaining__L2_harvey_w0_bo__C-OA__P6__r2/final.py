import json
import math
import time
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    n = len(edges) - 1
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    lo, hi = payload['threshold_range']
    candidates = [s for s in range(n - 1) if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(v > 0 for v in counts) < 2:
            return []
        total = math.fsum(counts)
        weights = [v / total for v in counts]
        mean = math.fsum(w * x for w, x in zip(weights, centres))
        variance = math.fsum(w * (x - mean) ** 2 for w, x in zip(weights, centres))
        result = []
        for s in candidates:
            p0 = math.fsum(weights[:s + 1])
            p1 = math.fsum(weights[s + 1:])
            if p0 == 0 or p1 == 0:
                continue
            m0 = math.fsum(weights[i] * centres[i] for i in range(s + 1)) / p0
            m1 = math.fsum(weights[i] * centres[i] for i in range(s + 1, n)) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            result.append((s, float(eta)))
        return result

    bmax = []
    selected = []
    for index, tile in enumerate(payload['tiles']):
        value = None
        if 2 * tile['valid_pixels'] >= tile['tile_pixels']:
            scores = criteria(tile['counts'])
            if scores:
                value = float(max(v for _, v in scores))
        bmax.append(value)
        if value is not None and value > payload['bmax_cutoff']:
            selected.append(int(index))
    answer = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return answer
    pooled = [math.fsum(payload['tiles'][j]['counts'][i] for j in selected)
              for i in range(n)]
    scores = criteria(pooled)
    maximum = max(v for _, v in scores)
    split, criterion = next((s, v) for s, v in scores if v >= maximum - 1e-12)
    answer.update(status='OK', split_index=int(split),
                  threshold=float(edges[split + 1]), criterion=float(criterion))
    return answer


def rectangle(ee, cfg, row, col, size):
    a, b, c, d, e, f = cfg['window_transform']
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x in (col, col + size) for y in (row, row + size)]
    coords = [min(x for x, y in corners), min(y for x, y in corners),
              max(x for x, y in corners), max(y for x, y in corners)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg['crs']), geodesic=False)


def parse_histogram(raw, edges):
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError('Malformed non-empty fixed histogram')
    counts = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('Malformed histogram row')
        left, count = pair
        if (not math.isfinite(left) or abs(left - edges[i]) > 1e-9
                or not math.isfinite(count) or count < 0 or int(count) != count):
            raise ValueError('Invalid fixed histogram values')
        counts.append(int(count))
    return counts


def fetch(obj):
    for attempt in range(5):
        try:
            return obj.getInfo()
        except Exception as exc:
            text = str(exc).lower()
            if attempt == 4 or not any(x in text for x in ('concurrent aggregations', '429', '503', 'timed out', 'internal error')):
                raise
            time.sleep(2 ** (attempt + 1))


def analyse(ee, image, cfg):
    h = cfg['histogram']
    edges = [h['min'] + i * (h['max'] - h['min']) / h['bins']
             for i in range(h['bins'] + 1)]
    size = cfg['tile_size']
    tiles = []
    reducer = ee.Reducer.fixedHistogram(h['min'], h['max'], h['bins'], False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    for row in range(0, cfg['height'], size):
        for col in range(0, cfg['width'], size):
            args = {'geometry': rectangle(ee, cfg, row, col, size),
                    'crs': cfg['crs'], 'crsTransform': cfg['window_transform'],
                    'maxPixels': cfg['max_pixels'], 'tileScale': cfg['tile_scale'],
                    'bestEffort': False}
            raw = fetch(image.reduceRegion(reducer=reducer, **args))
            if 'VV_count' not in raw:
                raise ValueError('Missing count reduction output')
            value = raw.get('VV_count')
            value = 0 if value is None else value
            if not math.isfinite(value) or value != int(value) or not 0 <= value <= size * size:
                raise ValueError('Invalid observation count')
            tiles.append({'counts': parse_histogram(raw.get('VV_histogram'), edges),
                          'valid_pixels': int(value), 'tile_pixels': size * size})
    result = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                        'bmax_cutoff': cfg['bmax_cutoff'],
                        'threshold_range': cfg['threshold_range']})
    result['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
    result['pooled_histogram_counts'] = [sum(tiles[j]['counts'][i] for j in result['selected_tiles'])
                                          for i in range(h['bins'])]
    if result['status'] == 'OK':
        water = image.lt(result['threshold'])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return result, water


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    dates, water = {}, {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        dates[date], water[date] = analyse(ee, image, cfg)
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    missing = wc.mask().unmask(0, False).eq(0)
    known = explicit_known.Or(missing.And(obs.gt(0).unmask(0, False)))
    permanent = wc.eq(3).unmask(0, False)
    flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county))
    outputs = {}
    for name, image in [('pre_water', water['pre']), ('post_water', water['post']), ('flood', flood)]:
        receipt = rio.save_raster(image.rename(name).toUint8(), name)
        if not isinstance(receipt, dict) or receipt.get('status') != 'completed':
            raise RuntimeError('Raster export did not complete: ' + name)
        outputs[name] = receipt
    result = {'status': 'OK' if all(dates[d]['status'] == 'OK' for d in dates) else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
