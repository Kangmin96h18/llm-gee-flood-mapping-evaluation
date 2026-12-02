import json
import sys


def bmax_otsu(payload):
    """
    Pure Bmax-Otsu threshold selection function.
    No GEE calls, no file/network I/O.
    """
    bin_edges = payload['bin_edges']
    tiles = payload['tiles']
    bmax_cutoff = payload['bmax_cutoff']
    threshold_range = payload['threshold_range']

    lo, hi = threshold_range
    B = len(bin_edges) - 1
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Candidate splits: s = 0..B-2 where lo <= edge_{s+1} <= hi (inclusive)
    candidate_splits = []
    for s in range(B - 1):
        if lo <= bin_edges[s + 1] <= hi:
            candidate_splits.append(s)

    def compute_eta(counts, s):
        """Compute normalised between-class variance eta(s). Returns None if undefined."""
        total = sum(counts)
        if total == 0:
            return None
        positive_bins = sum(1 for c in counts if c > 0)
        if positive_bins < 2:
            return None

        mean_all = sum(counts[i] * centres[i] for i in range(B)) / total
        sigma_t_sq = sum(counts[i] * (centres[i] - mean_all) ** 2 for i in range(B)) / total

        if sigma_t_sq == 0:
            return None

        c0 = sum(counts[i] for i in range(s + 1))
        c1 = sum(counts[i] for i in range(s + 1, B))

        if c0 == 0 or c1 == 0:
            return None

        P0 = c0 / total
        P1 = c1 / total
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / c0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / c1

        eta = P0 * P1 * (m0 - m1) ** 2 / sigma_t_sq
        return eta

    def histogram_defined(counts):
        total = sum(counts)
        if total == 0:
            return False
        positive_bins = sum(1 for c in counts if c > 0)
        if positive_bins < 2:
            return False
        return True

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        counts = tile['counts']
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        # Eligibility: at least half of tile pixels valid
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        # Check histogram definedness
        if not histogram_defined(counts):
            tile_bmax.append(None)
            continue

        # Compute max eta over defined candidate splits
        best_eta = None
        for s in candidate_splits:
            eta = compute_eta(counts, s)
            if eta is not None:
                if best_eta is None or eta > best_eta:
                    best_eta = eta

        if best_eta is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(best_eta)
            if best_eta > bmax_cutoff:
                selected_tiles.append(idx)

    # No tiles selected
    if not selected_tiles:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None
        }

    # Pool counts from selected tiles
    pooled = [0.0] * B
    for idx in selected_tiles:
        for i in range(B):
            pooled[i] += tiles[idx]['counts'][i]

    # Otsu split on pooled histogram
    eta_values = {}
    for s in candidate_splits:
        eta = compute_eta(pooled, s)
        if eta is not None:
            eta_values[s] = eta

    if not eta_values:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None
        }

    eta_max = max(eta_values.values())

    # Choose smallest s with eta(s) >= eta_max - 1e-12
    best_s = None
    for s in candidate_splits:
        if s in eta_values and eta_values[s] >= eta_max - 1e-12:
            best_s = s
            break

    threshold = bin_edges[best_s + 1]
    criterion = eta_values[best_s]

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': best_s,
        'threshold': threshold,
        'criterion': criterion
    }


if __name__ == "__main__":
    import runner_io_main
    import ee
    import numpy as np

    # Read task.json
    with open('task.json', 'r', encoding='utf-8') as f:
        task = json.load(f)

    # Initialize GEE via helper (must be first GEE interaction)
    county_mask_ret, jrc_waterclass_ret, jrc_valid_obs_ret = runner_io_main.get_inputs()

    crs = task['crs']
    window_transform = task['window_transform']
    width = task['width']
    height = task['height']
    max_pixels = task['max_pixels']
    tile_scale = task['tile_scale']
    tile_size = task['tile_size']
    bmax_cutoff = task['bmax_cutoff']
    threshold_range = task['threshold_range']
    hist_min = task['histogram']['min']
    hist_max = task['histogram']['max']
    hist_bins = task['histogram']['bins']

    # Load images using proper asset paths
    # County mask from the specified asset
    county_mask = ee.Image(task['county_asset_id']).select(task['county_asset_band'])

    # JRC waterClass from YearlyHistory 2016
    jrc_waterclass = ee.ImageCollection('JRC/GSW1_4/YearlyHistory') \
        .filterDate('2016-01-01', '2017-01-01').first().select('waterClass')

    # JRC valid_obs from Metadata
    jrc_valid_obs = ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')

    # Load S1 scenes, select VV only (already dB)
    pre_scene = ee.Image(task['pre_id']).select('VV')
    post_scene = ee.Image(task['post_id']).select('VV')

    # Bin edges for histogram
    bin_edges = [hist_min + i * (hist_max - hist_min) / hist_bins for i in range(hist_bins + 1)]

    def get_tile_geom(tile_i, tile_j):
        """Construct tile rectangle geometry from the frozen affine grid."""
        col_start = tile_size * tile_j
        col_end = tile_size * (tile_j + 1)
        row_start = tile_size * tile_i
        row_end = tile_size * (tile_i + 1)

        a, b, c, d, e, f = window_transform
        xmin = a * col_start + b * row_start + c
        xmax = a * col_end + b * row_start + c
        ymin = a * col_start + e * row_end + f
        ymax = a * col_start + e * row_start + f

        coords = [[xmin, ymin], [xmax, ymax]]
        return ee.Geometry.Rectangle(coords, proj=ee.Projection(crs), geodesic=False)

    def extract_histogram(hist_info):
        """Extract 256 counts from GEE histogram result. Zeros for missing/empty."""
        if hist_info is None:
            return [0] * hist_bins
        if isinstance(hist_info, list) and len(hist_info) == 0:
            return [0] * hist_bins
        if isinstance(hist_info, list) and len(hist_info) == hist_bins:
            # List of [edge, count] pairs
            if isinstance(hist_info[0], list) and len(hist_info[0]) == 2:
                return [float(pair[1]) for pair in hist_info]
            # Flat list of counts
            if isinstance(hist_info[0], (int, float)):
                return [float(x) for x in hist_info]
        # Malformed non-empty histogram is an error
        raise ValueError(
            f"Malformed histogram: type={type(hist_info)}, "
            f"len={len(hist_info) if isinstance(hist_info, list) else 'N/A'}"
        )

    def process_date(scene):
        """Process one date: collect tile data and run bmax_otsu."""
        tiles = []

        for i in range(8):
            for j in range(8):
                geom = get_tile_geom(i, j)

                # VV masked by county (preserves VV observation mask)
                vv_masked = scene.updateMask(county_mask)

                # Histogram reduction
                hist_reducer = ee.Reducer.fixedHistogram(
                    hist_min, hist_max, hist_bins, False
                ).unweighted()
                hist_result = vv_masked.reduceRegion(
                    reducer=hist_reducer,
                    geometry=geom,
                    crs=crs,
                    crsTransform=window_transform,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False
                )

                # Valid pixel count
                count_result = vv_masked.reduceRegion(
                    reducer=ee.Reducer.count(),
                    geometry=geom,
                    crs=crs,
                    crsTransform=window_transform,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False
                )

                # Retrieve histogram
                hist_info_raw = hist_result.getInfo()
                vv_hist = None
                if hist_info_raw is not None and isinstance(hist_info_raw, dict):
                    vv_hist = hist_info_raw.get('VV', None)
                counts = extract_histogram(vv_hist)

                # Retrieve valid pixel count
                count_info_raw = count_result.getInfo()
                vp = 0
                if count_info_raw is not None and isinstance(count_info_raw, dict):
                    vp = count_info_raw.get('VV', 0)
                if vp is None:
                    vp = 0
                valid_pixels = int(vp)

                tiles.append({
                    'counts': counts,
                    'valid_pixels': valid_pixels,
                    'tile_pixels': tile_size * tile_size
                })

        payload = {
            'bin_edges': bin_edges,
            'tiles': tiles,
            'bmax_cutoff': bmax_cutoff,
            'threshold_range': threshold_range
        }

        result = bmax_otsu(payload)

        # Compute pooled histogram counts for result.json
        pooled_counts = [0] * hist_bins
        for idx in result['selected_tiles']:
            for k in range(hist_bins):
                pooled_counts[k] += tiles[idx]['counts'][k]

        return result, tiles, pooled_counts

    # Process both dates
    pre_result, pre_tiles, pre_pooled = process_date(pre_scene)
    post_result, post_tiles, post_pooled = process_date(post_scene)

    pre_ok = (pre_result['status'] == 'OK')
    post_ok = (post_result['status'] == 'OK')

    # JRC derived layers
    wc_in_123 = jrc_waterclass.gte(1).And(jrc_waterclass.lte(3)).unmask(0)
    wc_masked_with_obs = jrc_waterclass.mask().Not().And(jrc_valid_obs.gt(0)).unmask(0)
    jrc_known = wc_in_123.Or(wc_masked_with_obs)
    permanent = jrc_waterclass.eq(3).unmask(0)

    # --- Pre water image ---
    if pre_ok:
        pre_threshold = pre_result['threshold']
        pre_water_val = pre_scene.lt(pre_threshold).toInt()
        pre_water_mask = county_mask.And(pre_scene.mask())
        pre_water_img = pre_water_val.updateMask(pre_water_mask).rename('pre_water')
    else:
        pre_water_img = ee.Image.constant(0).toInt().updateMask(
            ee.Image.constant(0)
        ).rename('pre_water')

    # --- Post water image ---
    if post_ok:
        post_threshold = post_result['threshold']
        post_water_val = post_scene.lt(post_threshold).toInt()
        post_water_mask = county_mask.And(post_scene.mask())
        post_water_img = post_water_val.updateMask(post_water_mask).rename('post_water')
    else:
        post_water_img = ee.Image.constant(0).toInt().updateMask(
            ee.Image.constant(0)
        ).rename('post_water')

    # --- Flood image ---
    if pre_ok and post_ok:
        pre_thr = pre_result['threshold']
        post_thr = post_result['threshold']

        pre_water_class = pre_scene.lt(pre_thr)
        post_water_class = post_scene.lt(post_thr)

        flood_val = post_water_class.And(pre_water_class.Not()).And(permanent.Not()).toInt()
        flood_mask = county_mask.And(pre_scene.mask()).And(post_scene.mask()).And(jrc_known)
        flood_img = flood_val.updateMask(flood_mask).rename('flood')
    else:
        flood_img = ee.Image.constant(0).toInt().updateMask(
            ee.Image.constant(0)
        ).rename('flood')

    # Export all three outputs
    receipts = {}
    receipts['pre_water'] = runner_io_main.save_raster(pre_water_img, 'pre_water')
    receipts['post_water'] = runner_io_main.save_raster(post_water_img, 'post_water')
    receipts['flood'] = runner_io_main.save_raster(flood_img, 'flood')

    # --- Build result.json ---
    def sanitize(val):
        """Ensure JSON-safe: convert numpy scalars, forbid NaN/Inf."""
        if val is None:
            return None
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            v = float(val)
            if v != v or v == float('inf') or v == float('-inf'):
                raise ValueError("NaN or Infinity encountered")
            return v
        if isinstance(val, float):
            if val != val or val == float('inf') or val == float('-inf'):
                raise ValueError("NaN or Infinity encountered")
            return val
        if isinstance(val, int):
            return val
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, list):
            return [sanitize(x) for x in val]
        if isinstance(val, dict):
            return {str(k): sanitize(v) for k, v in val.items()}
        return val

    top_status = 'OK' if (pre_ok and post_ok) else 'NO_BIMODAL_TILE'

    result_json = {
        'status': top_status,
        'pre': {
            'status': pre_result['status'],
            'tile_valid_pixels': sanitize([t['valid_pixels'] for t in pre_tiles]),
            'tile_bmax': sanitize(pre_result['tile_bmax']),
            'selected_tiles': sanitize(pre_result['selected_tiles']),
            'split_index': sanitize(pre_result['split_index']),
            'threshold': sanitize(pre_result['threshold']),
            'criterion': sanitize(pre_result['criterion']),
            'pooled_histogram_counts': sanitize(pre_pooled)
        },
        'post': {
            'status': post_result['status'],
            'tile_valid_pixels': sanitize([t['valid_pixels'] for t in post_tiles]),
            'tile_bmax': sanitize(post_result['tile_bmax']),
            'selected_tiles': sanitize(post_result['selected_tiles']),
            'split_index': sanitize(post_result['split_index']),
            'threshold': sanitize(post_result['threshold']),
            'criterion': sanitize(post_result['criterion']),
            'pooled_histogram_counts': sanitize(post_pooled)
        },
        'outputs': {
            'pre_water': sanitize(receipts['pre_water']),
            'post_water': sanitize(receipts['post_water']),
            'flood': sanitize(receipts['flood'])
        }
    }

    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)

    sys.exit(0)
