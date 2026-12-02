import json
import math
from pathlib import Path


def bmax_otsu(payload):
    edges = [float(v) for v in payload['bin_edges']]
    if len(edges) < 2 or any(not math.isfinite(x) for x in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Invalid bin edges')
    n = len(edges) - 1
    lo, hi = map(float, payload['threshold_range'])
    cutoff = float(payload['bmax_cutoff'])
    if not lo <= hi or not 0 < cutoff < 1:
        raise ValueError('Invalid parameters')
    centers = [edges[i] / 2.0 + edges[i+1] / 2.0 for i in range(n)]
    # Eta is invariant to an affine transformation of the centres.
    scale = max(abs(x) for x in centers) or 1.0
    centers = [x / scale for x in centers]
    candidates = [s for s in range(n - 1) if lo <= edges[s+1] <= hi]

    def scores(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        m = max(counts)
        weights = [c / m for c in counts]
        total = math.fsum(weights)
        mean = math.fsum(w*x for w, x in zip(weights, centers)) / total
        var = math.fsum(w*(x-mean)**2 for w, x in zip(weights, centers)) / total
        out = []
        for s in candidates:
            w0 = math.fsum(weights[:s+1])
            w1 = math.fsum(weights[s+1:])
            if w0 <= 0 or w1 <= 0:
                continue
            m0 = math.fsum(weights[i]*centers[i] for i in range(s+1)) / w0
            m1 = math.fsum(weights[i]*centers[i] for i in range(s+1, n)) / w1
            eta = (w0 / total) * (w1 / total) * (m0 - m1)**2 / var
            if not math.isfinite(eta):
                raise ValueError('Nonfinite criterion')
            out.append((s, float(eta)))
        return out

    tiles = payload['tiles']
    if not tiles:
        raise ValueError('Empty tile list')
    bmax = []
    selected = []
    all_counts = []
    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile['counts']]
        if len(counts) != n or any(not math.isfinite(c) or c < 0 for c in counts):
            raise ValueError('Invalid counts')
        valid, pixels = tile['valid_pixels'], tile['tile_pixels']
        if not (0 <= valid <= pixels and pixels > 0):
            raise ValueError('Invalid pixel counts')
        all_counts.append(counts)
        vals = scores(counts) if 2 * valid >= pixels else []
        value = max((v for _, v in vals), default=None)
        bmax.append(value)
        if value is not None and value > cutoff:
            selected.append(int(idx))
    result = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return result
    pooled = [math.fsum(all_counts[t][i] for t in selected) for i in range(n)]
    vals = scores(pooled)
    maximum = max(v for _, v in vals)
    s, eta = next((s, v) for s, v in vals if v >= maximum - 1e-12)
    result.update(status='OK', split_index=int(s), threshold=float(edges[s+1]), criterion=float(eta))
    return result


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    projection = ee.Projection(cfg['crs'])
    size = cfg['tile_size']
    nbin = cfg['histogram']['bins']
    hmin, hmax = cfg['histogram']['min'], cfg['histogram']['max']
    edges = [hmin + i * (hmax - hmin) / nbin for i in range(nbin+1)]

    def rectangle(row, col):
        corners = [(tr[0]*c + tr[1]*r + tr[2], tr[3]*c + tr[4]*r + tr[5])
                   for r in (row, row+size) for c in (col, col+size)]
        return ee.Geometry.Rectangle([min(p[0] for p in corners), min(p[1] for p in corners),
                                      max(p[0] for p in corners), max(p[1] for p in corners)],
                                     proj=projection, geodesic=False)

    geometries = [rectangle(row, col) for row in range(0, cfg['height'], size)
                  for col in range(0, cfg['width'], size)]
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbin, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)

    def parse_histogram(raw):
        if raw is None or raw == []:
            return [0] * nbin
        if not isinstance(raw, list) or len(raw) != nbin:
            raise ValueError('Malformed nonempty histogram')
        counts = []
        for i, pair in enumerate(raw):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('Malformed histogram row')
            left, count = pair
            if (not math.isfinite(left) or abs(left - edges[i]) > 1e-9
                    or not math.isfinite(count) or count < 0 or int(count) != count):
                raise ValueError('Malformed histogram values')
            counts.append(int(count))
        return counts

    images = {d: ee.Image(cfg[d+'_id']).select('VV').updateMask(county) for d in ('pre', 'post')}
    dates, waters = {}, {}
    for date in ('pre', 'post'):
        image = images[date]
        reductions = []
        for geom in geometries:
            reductions.append(image.reduceRegion(reducer=reducer, geometry=geom,
                crs=cfg['crs'], crsTransform=tr, maxPixels=cfg['max_pixels'],
                tileScale=cfg['tile_scale'], bestEffort=False))
        raw_tiles = []
        for start in range(0, len(reductions), 8):
            raw_tiles.extend(ee.List(reductions[start:start+8]).getInfo())
        tiles = []
        for raw in raw_tiles:
            valid = raw.get('VV_count')
            valid = 0 if valid is None else valid
            if not math.isfinite(valid) or int(valid) != valid or not 0 <= valid <= size*size:
                raise ValueError('Invalid valid-pixel reduction')
            tiles.append({'counts': parse_histogram(raw.get('VV_histogram')),
                          'valid_pixels': int(valid), 'tile_pixels': int(size*size)})
        result = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                            'bmax_cutoff': cfg['bmax_cutoff'],
                            'threshold_range': cfg['threshold_range']})
        pooled = [sum(tiles[t]['counts'][i] for t in result['selected_tiles']) for i in range(nbin)]
        dates[date] = dict(result)
        dates[date]['tile_valid_pixels'] = [t['valid_pixels'] for t in tiles]
        dates[date]['pooled_histogram_counts'] = pooled
        if result['status'] == 'OK':
            waters[date] = image.lt(result['threshold']).rename('water')
        else:
            waters[date] = image.multiply(0).updateMask(ee.Image.constant(0)).rename('water')

    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    flood = (waters['post'].And(waters['pre'].Not()).And(permanent.Not())
             .updateMask(known).updateMask(county).rename('flood'))
    outputs = {}
    for name, image in (('pre_water', waters['pre']), ('post_water', waters['post']), ('flood', flood)):
        receipt = rio.save_raster(image, name)
        if receipt.get('status') != 'completed':
            raise RuntimeError('Export did not complete: ' + name)
        outputs[name] = receipt
    result = {'status': 'OK' if all(dates[d]['status'] == 'OK' for d in dates) else 'NO_BIMODAL_TILE',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
