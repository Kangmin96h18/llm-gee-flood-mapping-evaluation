"""Solution for L2 global Kittler pre/post flood workflow."""
import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth threshold selection.

    Args:
        counts: B finite nonnegative counts (fractional allowed).
        bin_edges: B+1 increasing finite bin edges.
        threshold_range: inclusive [lo, hi] for candidate thresholds.

    Returns:
        dict with exactly status, split_index, threshold, criterion.
    """
    B = len(counts)
    if B < 1:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None,
                'threshold': None, 'criterion': None}

    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    # Bin centres
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    total = sum(counts)
    if total <= 0:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None,
                'threshold': None, 'criterion': None}

    candidates = []

    for s in range(B - 1):
        edge = bin_edges[s + 1]
        if edge < lo or edge > hi:
            continue

        c0 = counts[:s + 1]
        c1 = counts[s + 1:]

        sum_c0 = sum(c0)
        sum_c1 = sum(c1)

        P0 = sum_c0 / total
        P1 = sum_c1 / total

        # Empty class check
        if P0 <= 0.0 or P1 <= 0.0:
            continue

        # Non-positive variance: fewer than two bins with positive count
        pos_c0 = sum(1 for c in c0 if c > 0)
        pos_c1 = sum(1 for c in c1 if c > 0)
        if pos_c0 < 2 or pos_c1 < 2:
            continue

        # Population mean and variance for class 0
        mean0 = sum(c * x for c, x in zip(c0, centres[:s + 1])) / sum_c0
        var0 = sum(c * (x - mean0) ** 2 for c, x in zip(c0, centres[:s + 1])) / sum_c0

        # Population mean and variance for class 1
        mean1 = sum(c * x for c, x in zip(c1, centres[s + 1:])) / sum_c1
        var1 = sum(c * (x - mean1) ** 2 for c, x in zip(c1, centres[s + 1:])) / sum_c1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        # J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)] - 2[P0 ln(P0) + P1 ln(P1)]
        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        candidates.append((s, J))

    if not candidates:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None,
                'threshold': None, 'criterion': None}

    J_min = min(J for _, J in candidates)

    # Choose smallest s with J(s) <= J_min + 1e-12
    for s, J in candidates:
        if J <= J_min + 1e-12:
            return {
                'status': 'OK',
                'split_index': s,
                'threshold': bin_edges[s + 1],
                'criterion': J
            }

    return {'status': 'NO_VALID_SPLIT', 'split_index': None,
            'threshold': None, 'criterion': None}


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    wt = cfg['window_transform']
    width = cfg['width']
    height = cfg['height']

    # Window rectangle from frozen affine grid
    xmin = wt[2]
    ymax = wt[5]
    xmax = xmin + width * wt[0]
    ymin = ymax + height * wt[4]
    rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax],
                                 proj=ee.Projection(crs), geodesic=False)

    red_args = {
        'geometry': rect,
        'crs': crs,
        'crsTransform': wt,
        'maxPixels': cfg['max_pixels'],
        'tileScale': cfg['tile_scale'],
        'bestEffort': False,
    }

    # Histogram parameters
    h_min = cfg['histogram']['min']
    h_max = cfg['histogram']['max']
    h_bins = cfg['histogram']['bins']
    bin_width = (h_max - h_min) / h_bins
    bin_edges = [h_min + i * bin_width for i in range(h_bins + 1)]
    threshold_range = cfg['threshold_range']

    # JRC known and permanent water
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    results = {}
    water_images = {}

    for date_key in ('pre', 'post'):
        img = ee.Image(cfg[date_key + '_id']).select('VV').toDouble()
        masked_img = img.updateMask(county)

        # Compute histogram over full window
        reducer = ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()
        raw_result = masked_img.reduceRegion(reducer=reducer, **red_args).getInfo()

        raw_hist = raw_result.get('VV') if raw_result else None

        counts = [0] * h_bins
        if raw_hist:
            if not isinstance(raw_hist, list):
                raise ValueError("malformed histogram result")
            for pair in raw_hist:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("malformed histogram entry")
                left_edge, count = float(pair[0]), float(pair[1])
                idx = int(round((left_edge - h_min) / bin_width))
                if idx < 0 or idx >= h_bins:
                    raise ValueError("malformed histogram: edge out of range")
                counts[idx] = count

        split_result = kittler_split(counts, bin_edges, threshold_range)

        # Build histogram_counts for JSON (ensure proper int types)
        hist_counts_json = []
        for c in counts:
            if isinstance(c, float) and c == int(c):
                hist_counts_json.append(int(c))
            else:
                hist_counts_json.append(c)

        date_result = {
            'status': split_result['status'],
            'split_index': split_result['split_index'],
            'threshold': split_result['threshold'],
            'criterion': split_result['criterion'],
            'histogram_counts': hist_counts_json,
        }
        results[date_key] = date_result

        if split_result['status'] == 'OK':
            threshold = split_result['threshold']
            water_images[date_key] = masked_img.lt(threshold)
        else:
            # Entirely masked image
            water_images[date_key] = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Flood computation
    if results['pre']['status'] == 'OK' and results['post']['status'] == 'OK':
        pre_w = water_images['pre']
        post_w = water_images['post']
        flood = post_w.And(pre_w.Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export all three rasters
    outputs = {}
    outputs['pre_water'] = rio.save_raster(water_images['pre'], 'pre_water')
    outputs['post_water'] = rio.save_raster(water_images['post'], 'post_water')
    outputs['flood'] = rio.save_raster(flood, 'flood')

    # Top-level status
    if (results['pre']['status'] == 'OK' and results['post']['status'] == 'OK'
            and all(outputs[k].get('status') == 'completed' for k in outputs)):
        top_status = 'OK'
    else:
        top_status = 'NO_VALID_SPLIT'

    result = {
        'task_id': cfg['task_id'],
        'status': top_status,
        'pre': results['pre'],
        'post': results['post'],
        'outputs': outputs,
    }

    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', cfg['task_id'], top_status)


if __name__ == '__main__':
    main()
