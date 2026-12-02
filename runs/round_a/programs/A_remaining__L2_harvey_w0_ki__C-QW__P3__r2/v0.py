import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth split function. No GEE or file/network I/O.

    Parameters
    ----------
    counts : sequence of B finite non-negative numbers (fractional allowed)
    bin_edges : sequence of B+1 increasing finite numbers
    threshold_range : [lo, hi] inclusive candidate threshold range

    Returns
    -------
    dict with exactly keys: status, split_index, threshold, criterion
    """
    B = len(counts)
    lo, hi = threshold_range

    if B < 2:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None,
                'threshold': None, 'criterion': None}

    total = sum(counts)
    if total <= 0:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None,
                'threshold': None, 'criterion': None}

    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    candidates = {}
    for s in range(B - 1):
        edge = bin_edges[s + 1]
        if edge < lo or edge > hi:
            continue

        # Clarification: non-positive variance iff fewer than two bins have positive count
        pos0 = sum(1 for i in range(s + 1) if counts[i] > 0)
        pos1 = sum(1 for i in range(s + 1, B) if counts[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        sum0 = sum(counts[i] for i in range(s + 1))
        sum1 = sum(counts[i] for i in range(s + 1, B))
        if sum0 <= 0 or sum1 <= 0:
            continue

        P0 = sum0 / total
        P1 = sum1 / total

        mean0 = sum(counts[i] * centres[i] for i in range(s + 1)) / sum0
        mean1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / sum1

        var0 = sum(counts[i] * (centres[i] - mean0) ** 2 for i in range(s + 1)) / sum0
        var1 = sum(counts[i] * (centres[i] - mean1) ** 2 for i in range(s + 1, B)) / sum1

        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        candidates[s] = J

    if not candidates:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None,
                'threshold': None, 'criterion': None}

    J_min = min(candidates.values())

    # Choose the smallest s with J(s) <= J_min + 1e-12
    for s in range(B - 1):
        if s in candidates and candidates[s] <= J_min + 1e-12:
            return {'status': 'OK', 'split_index': s,
                    'threshold': bin_edges[s + 1], 'criterion': candidates[s]}

    return {'status': 'NO_VALID_SPLIT', 'split_index': None,
            'threshold': None, 'criterion': None}


def _parse_histogram(raw, num_bins=256, hist_min=-40.0, hist_max=10.0):
    """Parse GEE fixedHistogram getInfo result into a counts list."""
    counts = [0.0] * num_bins
    if raw is None or (isinstance(raw, list) and len(raw) == 0):
        return counts
    if not isinstance(raw, list):
        raise ValueError("malformed non-empty histogram")
    bin_width = (hist_max - hist_min) / num_bins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram entry")
        left_edge = float(item[0])
        count = float(item[1])
        idx = int(round((left_edge - hist_min) / bin_width))
        if 0 <= idx < num_bins:
            counts[idx] = count
    return counts


def _json_counts(counts):
    """Convert counts to JSON-safe integers where possible."""
    out = []
    for c in counts:
        ic = int(round(c))
        out.append(ic if abs(c - ic) < 1e-9 else c)
    return out


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    tr = cfg['window_transform']
    w, h = cfg['width'], cfg['height']

    # Axis-aligned window rectangle on the frozen affine grid
    left = tr[2]
    top = tr[5]
    right = tr[2] + w * tr[0] + h * tr[1]
    bottom = tr[5] + w * tr[3] + h * tr[4]
    rect = ee.Geometry.Rectangle([left, bottom, right, top],
                                 proj=ee.Projection(crs), geodesic=False)

    # Load VV (already dB), preserve observation masks
    vv_pre = ee.Image(cfg['pre_id']).select('VV')
    vv_post = ee.Image(cfg['post_id']).select('VV')

    # Mask by county for statistics domain
    vv_pre_m = vv_pre.updateMask(county)
    vv_post_m = vv_post.updateMask(county)

    # Histogram reducer and reduction arguments
    hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    red_kwargs = {
        'geometry': rect,
        'crs': crs,
        'crsTransform': cfg['window_transform'],
        'maxPixels': cfg['max_pixels'],
        'tileScale': cfg['tile_scale'],
        'bestEffort': False,
    }

    # Compute histograms over the full window
    hist_pre_info = vv_pre_m.reduceRegion(reducer=hist_reducer, **red_kwargs).getInfo()
    hist_post_info = vv_post_m.reduceRegion(reducer=hist_reducer, **red_kwargs).getInfo()

    hist_pre_raw = hist_pre_info.get('VV') if hist_pre_info else None
    hist_post_raw = hist_post_info.get('VV') if hist_post_info else None

    counts_pre = _parse_histogram(hist_pre_raw)
    counts_post = _parse_histogram(hist_post_raw)

    # Bin edges: [-40, 10) split into 256 bins
    bin_edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]

    # Kittler split
    threshold_range = cfg['threshold_range']
    res_pre = kittler_split(counts_pre, bin_edges, threshold_range)
    res_post = kittler_split(counts_post, bin_edges, threshold_range)

    # JRC known and permanent water masks
    wc_in_123 = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    obs_valid = obs.gt(0).unmask(0)
    wc_is_masked = wc.mask().Not()
    known = wc_in_123.Or(wc_is_masked.And(obs_valid))
    permanent = wc.eq(3).unmask(0)

    # Build water images
    if res_pre['status'] == 'OK':
        pre_water_img = vv_pre.lt(res_pre['threshold']).updateMask(county)
    else:
        pre_water_img = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if res_post['status'] == 'OK':
        post_water_img = vv_post.lt(res_post['threshold']).updateMask(county)
    else:
        post_water_img = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Build flood image
    if res_pre['status'] == 'OK' and res_post['status'] == 'OK':
        pre_w_val = vv_pre.lt(res_pre['threshold']).unmask(0)
        post_w_val = vv_post.lt(res_post['threshold']).unmask(0)
        flood_val = post_w_val.And(pre_w_val.Not()).And(permanent.Not())
        flood_mask = county.mask().And(vv_pre.mask()).And(vv_post.mask()).And(known)
        flood_img = flood_val.updateMask(flood_mask)
    else:
        flood_img = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export all three rasters
    outputs = {}
    outputs['pre_water'] = rio.save_raster(pre_water_img, 'pre_water')
    outputs['post_water'] = rio.save_raster(post_water_img, 'post_water')
    outputs['flood'] = rio.save_raster(flood_img, 'flood')

    # Top-level status
    both_ok = (res_pre['status'] == 'OK' and res_post['status'] == 'OK')
    all_completed = all(v.get('status') == 'completed' for v in outputs.values())
    top_status = 'OK' if (both_ok and all_completed) else 'NO_VALID_SPLIT'

    # Assemble result
    result = {
        'task_id': cfg['task_id'],
        'status': top_status,
        'pre': {
            'status': res_pre['status'],
            'split_index': res_pre['split_index'],
            'threshold': res_pre['threshold'],
            'criterion': res_pre['criterion'],
            'histogram_counts': _json_counts(counts_pre),
        },
        'post': {
            'status': res_post['status'],
            'split_index': res_post['split_index'],
            'threshold': res_post['threshold'],
            'criterion': res_post['criterion'],
            'histogram_counts': _json_counts(counts_post),
        },
        'outputs': outputs,
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', cfg['task_id'], top_status)


if __name__ == '__main__':
    main()
