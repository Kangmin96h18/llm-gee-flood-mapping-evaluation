"""L2 tile-based Bmax-Otsu pre/post flood workflow.

Reads task.json, pulls the frozen-window inputs through runner_io_s24,
computes per-tile fixed histograms and valid-pixel counts for both
Sentinel-1 dates, applies the pure bmax_otsu decision function, builds
water/flood masks and exports the three allowed rasters plus result.json.
"""

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


def bmax_otsu(payload):
    """Pure Bmax-Otsu decision function (no GEE calls, no file/network I/O).

    payload keys:
      bin_edges      : B+1 strictly increasing finite edges (B >= 1)
      tiles          : non-empty row-major list of dicts with
                       counts (B nonnegative finite numbers),
                       valid_pixels (int, 0 <= vp <= tile_pixels),
                       tile_pixels (int > 0)
      bmax_cutoff    : float in (0, 1)
      threshold_range: inclusive [lo, hi] with lo <= hi

    Returns dict with status, tile_bmax, selected_tiles, split_index,
    threshold and criterion (plain Python types only).
    """
    edges = [float(v) for v in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = float(payload['bmax_cutoff'])
    lo = float(payload['threshold_range'][0])
    hi = float(payload['threshold_range'][1])

    n_bins = len(edges) - 1
    if n_bins < 1:
        raise ValueError('bin_edges must provide B+1 edges with B >= 1')
    for v in edges:
        if not math.isfinite(v):
            raise ValueError('bin_edges must be finite')
    for i in range(n_bins):
        if not edges[i] < edges[i + 1]:
            raise ValueError('bin_edges must be strictly increasing')
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError('tiles must be a non-empty list')
    if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
        raise ValueError('bmax_cutoff must lie strictly between 0 and 1')
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError('threshold_range must be inclusive [lo, hi] with lo <= hi')

    centers = [(edges[i] + edges[i + 1]) * 0.5 for i in range(n_bins)]
    candidate = set()
    for s in range(n_bins - 1):
        if lo <= edges[s + 1] <= hi:
            candidate.add(s)

    def eta_map(counts):
        """Defined-candidate eta values {split: eta}; None if histogram undefined."""
        total = math.fsum(counts)
        if total <= 0.0:
            return None
        positive = 0
        for v in counts:
            if v > 0.0:
                positive += 1
        if positive < 2:
            return None  # sigma_T^2 would be exactly zero; apply rule directly
        total_wx = math.fsum(counts[i] * centers[i] for i in range(n_bins))
        mean = total_wx / total
        var = math.fsum(counts[i] * (centers[i] - mean) ** 2 for i in range(n_bins)) / total
        if not var > 0.0:
            return None
        out = {}
        w0 = 0.0
        wx0 = 0.0
        for s in range(n_bins - 1):
            w0 += counts[s]
            wx0 += counts[s] * centers[s]
            if s in candidate:
                w1 = total - w0
                if w0 > 0.0 and w1 > 0.0:
                    m0 = wx0 / w0
                    m1 = (total_wx - wx0) / w1
                    out[s] = (w0 / total) * (w1 / total) * ((m0 - m1) ** 2) / var
        return out

    tile_bmax = []
    tile_counts = []
    for tile in tiles:
        counts = [float(v) for v in tile['counts']]
        if len(counts) != n_bins:
            raise ValueError('counts length differs from the number of bins')
        for v in counts:
            if not math.isfinite(v) or v < 0.0:
                raise ValueError('counts must be nonnegative finite numbers')
        tile_counts.append(counts)
        vp = tile['valid_pixels']
        tp = tile['tile_pixels']
        if isinstance(vp, float) and vp.is_integer():
            vp = int(vp)
        if isinstance(tp, float) and tp.is_integer():
            tp = int(tp)
        if isinstance(vp, bool) or not isinstance(vp, int):
            raise ValueError('valid_pixels must be an integer')
        if isinstance(tp, bool) or not isinstance(tp, int) or tp <= 0:
            raise ValueError('tile_pixels must be a positive integer')
        if vp < 0 or vp > tp:
            raise ValueError('valid_pixels must satisfy 0 <= valid_pixels <= tile_pixels')
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue
        etas = eta_map(counts)
        if etas is None or not etas:
            tile_bmax.append(None)
        else:
            tile_bmax.append(float(max(etas.values())))

    selected = [k for k in range(len(tile_bmax))
                if tile_bmax[k] is not None and tile_bmax[k] > cutoff]
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
                'selected_tiles': [], 'split_index': None,
                'threshold': None, 'criterion': None}

    pooled = [0.0] * n_bins
    for k in selected:
        for i in range(n_bins):
            pooled[i] += tile_counts[k][i]
    etas = eta_map(pooled)
    if etas is None or not etas:
        raise ValueError('pooled histogram of selected tiles has no defined candidate split')
    best = max(etas.values())
    split = None
    for s in sorted(etas):
        if etas[s] >= best - 1e-12:
            split = s
            break
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(split), 'threshold': float(edges[split + 1]),
            'criterion': float(etas[split])}


def _json_count(value):
    f = float(value)
    if f.is_integer():
        return int(f)
    return f


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    ct = cfg['window_transform']
    ta, tb, tc, td, te, tf = ct
    hmin = cfg['histogram']['min']
    hmax = cfg['histogram']['max']
    nbins = int(cfg['histogram']['bins'])
    span = float(hmax) - float(hmin)
    edges = [float(hmin) + i * span / nbins for i in range(nbins + 1)]
    max_pixels = cfg['max_pixels']
    tile_scale = cfg['tile_scale']
    tile_size = int(cfg['tile_size'])
    n_rows = int(cfg['height']) // tile_size
    n_cols = int(cfg['width']) // tile_size
    tile_pixels = tile_size * tile_size
    proj = ee.Projection(crs)

    def tile_rect(i, j):
        cols = (j * tile_size, (j + 1) * tile_size)
        rows = (i * tile_size, (i + 1) * tile_size)
        xs = []
        ys = []
        for cc in cols:
            for rr in rows:
                xs.append(tc + ta * cc + tb * rr)
                ys.append(tf + td * cc + te * rr)
        return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                     proj=proj, geodesic=False)

    def red_args(geom):
        return {'geometry': geom, 'crs': crs, 'crsTransform': ct,
                'maxPixels': max_pixels, 'tileScale': tile_scale,
                'bestEffort': False}

    def parse_histogram(value):
        counts = [0.0] * nbins
        if value is None:
            return counts  # missing/null reduction result -> all-zero counts
        if not isinstance(value, (list, tuple)):
            raise ValueError('malformed histogram reduction result')
        if len(value) == 0:
            return counts  # empty reduction result -> all-zero counts
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError('malformed histogram bin entry')
            left = item[0]
            cnt = item[1]
            if left is None or cnt is None:
                raise ValueError('malformed histogram bin entry')
            left = float(left)
            cnt = float(cnt)
            if not math.isfinite(left) or not math.isfinite(cnt) or cnt < 0.0:
                raise ValueError('malformed histogram bin entry')
            idx = int(round((left - float(hmin)) * nbins / span))
            if idx < 0 or idx >= nbins:
                raise ValueError('histogram bin edge outside the fixed layout')
            if abs(edges[idx] - left) > 1e-6:
                raise ValueError('histogram bin edge does not match the fixed layout')
            counts[idx] += cnt
        return counts

    # JRC distinctions: known = waterClass in {1,2,3} OR (masked AND valid_obs > 0)
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    blank = ee.Image.constant(0).updateMask(ee.Image.constant(0))  # fully masked

    date_results = {}
    water = {}
    for date in ('pre', 'post'):
        vv = ee.Image(cfg[date + '_id']).select('VV').toDouble()
        vv_county = vv.updateMask(county)
        valid_img = vv_county.multiply(0).add(1).rename('valid')
        tiles = []
        for i in range(n_rows):
            for j in range(n_cols):
                rargs = red_args(tile_rect(i, j))
                raw_hist = vv_county.reduceRegion(
                    reducer=ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted(),
                    **rargs).getInfo()
                hist_value = None
                if raw_hist is not None:
                    if not isinstance(raw_hist, dict):
                        raise ValueError('unexpected histogram reduction result')
                    hist_value = raw_hist.get('VV')
                counts = parse_histogram(hist_value)
                raw_sum = valid_img.reduceRegion(
                    reducer=ee.Reducer.sum().unweighted(), **rargs).getInfo()
                vp = 0
                if isinstance(raw_sum, dict):
                    got = raw_sum.get('valid')
                    if got is not None:
                        vp = int(round(float(got)))
                tiles.append({'counts': counts, 'valid_pixels': vp,
                              'tile_pixels': tile_pixels})
        res = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                         'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0.0] * nbins
        for k in res['selected_tiles']:
            for i in range(nbins):
                pooled[i] += tiles[k]['counts'][i]
        date_results[date] = {
            'status': res['status'],
            'tile_valid_pixels': [int(t['valid_pixels']) for t in tiles],
            'tile_bmax': [None if v is None else float(v) for v in res['tile_bmax']],
            'selected_tiles': [int(k) for k in res['selected_tiles']],
            'split_index': None if res['split_index'] is None else int(res['split_index']),
            'threshold': None if res['threshold'] is None else float(res['threshold']),
            'criterion': None if res['criterion'] is None else float(res['criterion']),
            'pooled_histogram_counts': [_json_count(v) for v in pooled],
        }
        if res['status'] == 'OK':
            water[date] = vv_county.lt(res['threshold'])  # strict <, equality is non-water
        else:
            water[date] = blank  # entirely masked inside the county

    both_ok = (date_results['pre']['status'] == 'OK'
               and date_results['post']['status'] == 'OK')
    if both_ok:
        flood = (water['post'].And(water['pre'].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = blank

    outputs = {}
    outputs['pre_water'] = rio.save_raster(water['pre'], 'pre_water')
    outputs['post_water'] = rio.save_raster(water['post'], 'post_water')
    outputs['flood'] = rio.save_raster(flood, 'flood')

    completed = all(outputs[n].get('status') == 'completed'
                    for n in ('pre_water', 'post_water', 'flood'))
    status = 'OK' if (both_ok and completed) else 'NO_BIMODAL_TILE'
    result = {'status': status, 'pre': date_results['pre'],
              'post': date_results['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', status)


if __name__ == '__main__':
    main()
