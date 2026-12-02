"""L2: tile-based Bmax-Otsu pre/post flood workflow.

The module-level pure function bmax_otsu(payload) implements the tile
eligibility / Bmax / selection / pooling / Otsu split contract without
touching GEE or the file system.  The main flow (behind the __main__ guard)
reads task.json, obtains inputs via runner_io_s24.get_inputs(), runs the
per-tile fixedHistogram and valid-count reductions for both Sentinel-1
dates, calls bmax_otsu once per date with the actual GEE reduction results,
uses the returned threshold for classification, exports the three allowed
rasters via runner_io_s24.save_raster exactly once each and writes
result.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee
import runner_io_s24 as rio


# ---------------------------------------------------------------------------
# Pure function required by the contract (no GEE calls, no file/network I/O).
# ---------------------------------------------------------------------------
def bmax_otsu(payload):
    """Tile Bmax screening with pooled Otsu thresholding.

    payload keys:
      bin_edges       B+1 strictly increasing finite edges (B >= 1)
      tiles           non-empty list, row-major; each tile has
                      counts (B nonnegative finite numbers),
                      valid_pixels (int, 0 <= vp <= tile_pixels),
                      tile_pixels (int > 0)
      bmax_cutoff     0 < cutoff < 1
      threshold_range inclusive [lo, hi], lo <= hi

    Returns dict with status, tile_bmax, selected_tiles, split_index,
    threshold, criterion (plain Python float/int/None values).
    """
    edges = [float(e) for e in payload['bin_edges']]
    if len(edges) < 2:
        raise ValueError('bin_edges needs B+1 entries with B >= 1')
    n_bins = len(edges) - 1
    for prev_e, next_e in zip(edges, edges[1:]):
        if not math.isfinite(prev_e) or not (next_e > prev_e):
            raise ValueError('bin_edges must be finite and strictly increasing')
    if not math.isfinite(edges[-1]):
        raise ValueError('bin_edges must be finite')

    tiles = list(payload['tiles'])
    if not tiles:
        raise ValueError('tiles must be non-empty')

    cutoff = float(payload['bmax_cutoff'])
    thr_lo, thr_hi = payload['threshold_range']
    thr_lo = float(thr_lo)
    thr_hi = float(thr_hi)

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]
    # candidate splits s = 0 .. B-2 with lo <= edges[s+1] <= hi (inclusive)
    candidate = [thr_lo <= edges[s + 1] <= thr_hi for s in range(n_bins - 1)]

    def eta_pairs(counts):
        vals = [float(c) for c in counts]
        if len(vals) != n_bins:
            raise ValueError('counts length does not match bin_edges')
        for c in vals:
            if not math.isfinite(c) or c < 0.0:
                raise ValueError('counts must be nonnegative and finite')
        total = math.fsum(vals)
        if total <= 0.0:
            return None  # undefined: empty histogram
        positive = 0
        for c in vals:
            if c > 0.0:
                positive += 1
        if positive < 2:
            return None  # undefined: sigma_T^2 is exactly zero
        weighted_total = math.fsum(c * x for c, x in zip(vals, centres))
        mean_total = weighted_total / total
        var_total = math.fsum(c * (x - mean_total) ** 2 for c, x in zip(vals, centres)) / total
        if not var_total > 0.0:
            return None
        pairs = []
        w0 = 0.0
        wx0 = 0.0
        for s in range(n_bins - 1):
            w0 += vals[s]
            wx0 += vals[s] * centres[s]
            if not candidate[s]:
                continue
            w1 = total - w0
            if w0 <= 0.0 or w1 <= 0.0:
                continue  # undefined split (a class has zero total count)
            m0 = wx0 / w0
            m1 = (weighted_total - wx0) / w1
            eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / var_total
            pairs.append((s, eta))
        return pairs

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        if tile_pixels <= 0 or not (0 <= valid_pixels <= tile_pixels):
            raise ValueError('invalid valid_pixels/tile_pixels combination')
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)  # ineligible tile
            continue
        pairs = eta_pairs(tile['counts'])
        if not pairs:
            tile_bmax.append(None)  # undefined eta or no defined candidate
            continue
        bmax = max(eta for _, eta in pairs)
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(int(index))

    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
                'selected_tiles': [], 'split_index': None,
                'threshold': None, 'criterion': None}

    pooled = [0.0] * n_bins
    for index in selected:
        vals = [float(c) for c in tiles[index]['counts']]
        for b in range(n_bins):
            pooled[b] += vals[b]

    pairs = eta_pairs(pooled)
    if not pairs:  # defensive; cannot happen for a valid selected tile
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
                'selected_tiles': [], 'split_index': None,
                'threshold': None, 'criterion': None}

    eta_max = max(eta for _, eta in pairs)
    split_index, criterion = pairs[0]
    for s, eta in pairs:
        if eta >= eta_max - 1e-12:
            split_index, criterion = s, eta
            break

    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': int(split_index),
            'threshold': float(edges[split_index + 1]),
            'criterion': float(criterion)}


# ---------------------------------------------------------------------------
# Main GEE flow
# ---------------------------------------------------------------------------
def _json_number(value):
    """Convert a numeric reduction value to a plain JSON-safe int or float."""
    f = float(value)
    if not math.isfinite(f):
        raise ValueError('non-finite numeric result')
    return int(f) if f.is_integer() else f


def _tile_rectangle(cfg, row, col, tile_size):
    """Axis-aligned tile rectangle built from the frozen affine grid."""
    tr = cfg['window_transform']
    scale_x, shear_x, trans_x, shear_y, scale_y, trans_y = tr
    x0 = trans_x + scale_x * (col * tile_size) + shear_x * (row * tile_size)
    x1 = trans_x + scale_x * ((col + 1) * tile_size) + shear_x * ((row + 1) * tile_size)
    y0 = trans_y + shear_y * (col * tile_size) + scale_y * (row * tile_size)
    y1 = trans_y + shear_y * ((col + 1) * tile_size) + scale_y * ((row + 1) * tile_size)
    return ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(cfg['crs']), geodesic=False)


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()  # first Earth Engine interaction of the flow
    county = inputs['county_mask']
    water_class = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']

    hist = cfg['histogram']
    hmin = hist['min']
    hmax = hist['max']
    n_bins = int(hist['bins'])
    bin_width = (float(hmax) - float(hmin)) / n_bins

    tile_size = int(cfg['tile_size'])
    n_rows = int(cfg['height']) // tile_size
    n_cols = int(cfg['width']) // tile_size
    tile_pixels = tile_size * tile_size

    def reduction_kwargs(rect):
        return {'geometry': rect,
                'crs': cfg['crs'],
                'crsTransform': cfg['window_transform'],
                'maxPixels': cfg['max_pixels'],
                'tileScale': cfg['tile_scale'],
                'bestEffort': False}

    def parse_histogram(raw):
        """Map a fixedHistogram result onto the frozen bin layout."""
        counts = [0] * n_bins
        if raw is None:
            return counts  # missing/null/empty reduction -> all zero counts
        if not isinstance(raw, (list, tuple)):
            raise ValueError('malformed histogram reduction result')
        for pair in raw:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('malformed histogram pair')
            left = float(pair[0])
            value = float(pair[1])
            index = int(round((left - float(hmin)) / bin_width))
            if not (0 <= index < n_bins):
                raise ValueError('histogram bin edge outside the fixed range')
            counts[index] += int(value) if value.is_integer() else value
        return counts

    def analyse_date(key):
        vv = ee.Image(cfg[key + '_id']).select('VV')  # already dB, keep mask
        vv_county = vv.updateMask(county)             # county AND observation mask
        hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, n_bins, False).unweighted()
        count_reducer = ee.Reducer.count()
        tile_counts = []
        tile_valid = []
        tile_entries = []
        for row in range(n_rows):
            for col in range(n_cols):
                rect = _tile_rectangle(cfg, row, col, tile_size)
                kwargs = reduction_kwargs(rect)
                result = vv_county.reduceRegion(reducer=hist_reducer, **kwargs).getInfo()
                raw = result.get('VV') if isinstance(result, dict) else None
                counts = parse_histogram(raw)
                cresult = vv_county.reduceRegion(reducer=count_reducer, **kwargs).getInfo()
                valid = 0
                if isinstance(cresult, dict) and cresult:
                    value = cresult.get('VV')
                    if value is None and len(cresult) == 1:
                        value = next(iter(cresult.values()))
                    if value is not None:
                        valid = int(round(float(value)))
                tile_counts.append(counts)
                tile_valid.append(valid)
                tile_entries.append({'counts': counts,
                                     'valid_pixels': valid,
                                     'tile_pixels': tile_pixels})
        payload = {'bin_edges': [float(hmin) + i * bin_width for i in range(n_bins + 1)],
                   'tiles': tile_entries,
                   'bmax_cutoff': cfg['bmax_cutoff'],
                   'threshold_range': cfg['threshold_range']}
        outcome = bmax_otsu(payload)
        pooled = [0] * n_bins
        for index in outcome['selected_tiles']:
            for b in range(n_bins):
                pooled[b] += tile_counts[index][b]
        if outcome['status'] == 'OK':
            water = vv_county.lt(outcome['threshold'])
        else:
            water = ee.Image.constant(0).updateMask(ee.Image.constant(0))
        date_result = {
            'status': outcome['status'],
            'tile_valid_pixels': [int(v) for v in tile_valid],
            'tile_bmax': [None if v is None else float(v) for v in outcome['tile_bmax']],
            'selected_tiles': [int(v) for v in outcome['selected_tiles']],
            'split_index': None if outcome['split_index'] is None else int(outcome['split_index']),
            'threshold': None if outcome['threshold'] is None else float(outcome['threshold']),
            'criterion': None if outcome['criterion'] is None else float(outcome['criterion']),
            'pooled_histogram_counts': [_json_number(c) for c in pooled],
        }
        return water.rename(key + '_water'), date_result

    pre_water, pre_result = analyse_date('pre')
    post_water, post_result = analyse_date('post')

    # JRC distinctions: known = waterClass in {1,2,3} OR (masked AND valid_obs>0)
    known = (water_class.eq(1).Or(water_class.eq(2)).Or(water_class.eq(3)).unmask(0)
             .Or(water_class.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    permanent = water_class.eq(3).unmask(0)

    if pre_result['status'] == 'OK' and post_result['status'] == 'OK':
        flood = (post_water.And(pre_water.Not()).And(permanent.Not())
                 .updateMask(known).rename('flood'))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('flood')

    outputs = {}
    outputs['pre_water'] = rio.save_raster(pre_water, 'pre_water')
    outputs['post_water'] = rio.save_raster(post_water, 'post_water')
    outputs['flood'] = rio.save_raster(flood, 'flood')

    exports_done = all(outputs[name].get('status') == 'completed'
                       for name in ('pre_water', 'post_water', 'flood'))
    both_ok = pre_result['status'] == 'OK' and post_result['status'] == 'OK'
    status = 'OK' if (both_ok and exports_done) else 'NO_BIMODAL_TILE'

    result = {'status': status, 'pre': pre_result, 'post': post_result, 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('SOLUTION_DONE', status)


if __name__ == '__main__':
    main()
