import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(x) for x in payload['bin_edges']]
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(edges) - 1)]
    lo, hi = payload['threshold_range']
    candidates = [i for i in range(len(centres) - 1) if lo <= edges[i + 1] <= hi]

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        total = math.fsum(counts)
        if total == 0:
            return []
        mean = math.fsum(c * x for c, x in zip(counts, centres)) / total
        variance = math.fsum(c * (x - mean) ** 2 for c, x in zip(counts, centres)) / total
        result = []
        for s in candidates:
            n0 = math.fsum(counts[:s + 1])
            n1 = math.fsum(counts[s + 1:])
            if n0 == 0 or n1 == 0:
                continue
            m0 = math.fsum(counts[i] * centres[i] for i in range(s + 1)) / n0
            m1 = math.fsum(counts[i] * centres[i] for i in range(s + 1, len(centres))) / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            result.append((s, float(eta)))
        return result

    tile_bmax = []
    selected = []
    for index, tile in enumerate(payload['tiles']):
        values = criteria(tile['counts']) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else []
        best = max((eta for _, eta in values), default=None)
        tile_bmax.append(best)
        if best is not None and best > payload['bmax_cutoff']:
            selected.append(index)
    answer = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return answer
    pooled = [math.fsum(payload['tiles'][j]['counts'][i] for j in selected)
              for i in range(len(centres))]
    values = criteria(pooled)
    maximum = max(eta for _, eta in values)
    s, eta = next((s, eta) for s, eta in values if eta >= maximum - 1e-12)
    answer.update(status='OK', split_index=int(s), threshold=edges[s + 1], criterion=eta)
    return answer


def main():
    import runner_io_s24
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_s24.get_inputs()
    import ee

    county = inputs['county_mask']
    transform = task['window_transform']
    projection = ee.Projection(task['crs'])
    width, height = task['width'], task['height']
    tile_size = task['tile_size']
    histogram = task['histogram']
    bins = histogram['bins']
    lower, upper = histogram['min'], histogram['max']
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]
    # The window affine already includes its translation within the parent grid.
    offsets = task['window_offsets_in_parent']
    if offsets['row'] < 0 or offsets['col'] < 0:
        raise ValueError('Invalid window offsets')

    def rectangle(row, col, rows, cols):
        a, b, c, d, e, f = transform
        corners = [(a * x + b * y + c, d * x + e * y + f)
                   for x in (col, col + cols) for y in (row, row + rows)]
        xs, ys = zip(*corners)
        return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                     proj=projection, geodesic=False)

    reducer = (ee.Reducer.fixedHistogram(lower, upper, bins, False).unweighted()
               .setOutputs(['histogram'])
               .combine(ee.Reducer.count().unweighted().setOutputs(['valid_pixels']),
                        sharedInputs=True))
    regions = [rectangle(row, col, tile_size, tile_size)
               for row in range(0, height, tile_size)
               for col in range(0, width, tile_size)]

    def decode_histogram(raw):
        if raw is None or raw == []:
            return [0] * bins
        if not isinstance(raw, list) or len(raw) != bins:
            raise ValueError('Malformed non-empty histogram')
        counts = []
        for i, pair in enumerate(raw):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('Malformed histogram row')
            edge, count = pair
            if (not math.isfinite(edge) or abs(edge - edges[i]) > 1e-10
                    or not math.isfinite(count) or count < 0):
                raise ValueError('Invalid histogram value')
            counts.append(int(count) if count == int(count) else float(count))
        return counts

    dates = {}
    waters = {}
    for date in ('pre', 'post'):
        vv = ee.Image(task[date + '_id']).select('VV').updateMask(county)
        reductions = [vv.reduceRegion(reducer=reducer, geometry=region,
                                     crs=task['crs'], crsTransform=transform,
                                     maxPixels=task['max_pixels'],
                                     tileScale=task['tile_scale'], bestEffort=False)
                      for region in regions]
        raw_tiles = ee.List(reductions).getInfo()
        tiles = []
        for raw in raw_tiles:
            count = raw.get('VV_valid_pixels')
            if count is None:
                count = 0
            if count != int(count):
                raise ValueError('Noninteger valid pixel count')
            tiles.append({'counts': decode_histogram(raw.get('VV_histogram')),
                          'valid_pixels': int(count), 'tile_pixels': tile_size * tile_size})
        answer = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                            'bmax_cutoff': task['bmax_cutoff'],
                            'threshold_range': task['threshold_range']})
        pooled = [sum(tiles[j]['counts'][i] for j in answer['selected_tiles'])
                  for i in range(bins)]
        dates[date] = dict(answer, tile_valid_pixels=[t['valid_pixels'] for t in tiles],
                           pooled_histogram_counts=pooled)
        if answer['status'] == 'OK':
            waters[date] = vv.lt(answer['threshold']).rename(date + '_water')
        else:
            waters[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(date + '_water')

    waterclass = inputs['jrc_waterclass']
    wc = waterclass.unmask(0, False)
    observed = inputs['jrc_valid_obs'].unmask(0, False).gt(0)
    wc_present = waterclass.mask().unmask(0, False).gt(0)
    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(wc_present.Not().And(observed))
    permanent = wc.eq(3)
    flood = (waters['post'].And(waters['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county).rename('flood'))
    outputs = {}
    for name, image in [('pre_water', waters['pre']), ('post_water', waters['post']), ('flood', flood)]:
        outputs[name] = runner_io_s24.save_raster(image, name)
    result = {'status': 'OK' if all(dates[d]['status'] == 'OK' for d in ('pre', 'post'))
              else 'NO_BIMODAL_TILE', 'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
