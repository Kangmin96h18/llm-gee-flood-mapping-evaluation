import json
import math
from pathlib import Path


def bmax_otsu(bin_edges, tiles, bmax_cutoff, threshold_range):
    """Pure Bmax-Otsu tile selection and pooled thresholding.

    Parameters
    ----------
    bin_edges : list of B+1 strictly increasing finite floats
    tiles : non-empty list of dicts with keys counts, valid_pixels, tile_pixels
    bmax_cutoff : float in (0,1)
    threshold_range : [lo, hi] inclusive

    Returns dict with status, tile_bmax, selected_tiles, split_index,
    threshold, criterion, pooled_histogram_counts.
    """
    B = len(bin_edges) - 1
    lo, hi = threshold_range

    # Bin centres
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Candidate splits: s in 0..B-2 where lo <= edge[s+1] <= hi
    candidates = [s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi]

    def compute_eta(counts, s):
        """Normalised between-class variance for split s, or None if undefined."""
        total = sum(counts)
        if total == 0:
            return None
        positive_bins = sum(1 for c in counts if c > 0)
        if positive_bins < 2:
            return None
        count0 = sum(counts[:s + 1])
        count1 = sum(counts[s + 1:])
        if count0 == 0 or count1 == 0:
            return None
        mean_all = sum(counts[i] * centres[i] for i in range(B)) / total
        var_all = sum(counts[i] * (centres[i] - mean_all) ** 2 for i in range(B)) / total
        if var_all == 0:
            return None
        P0 = count0 / total
        P1 = count1 / total
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / count0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / count1
        return P0 * P1 * (m0 - m1) ** 2 / var_all

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        counts = tile['counts']
        vp = tile['valid_pixels']
        tp = tile['tile_pixels']

        # Eligibility: at least half valid
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        # Whole-histogram validity
        total = sum(counts)
        positive_bins = sum(1 for c in counts if c > 0)
        if total == 0 or positive_bins < 2:
            tile_bmax.append(None)
            continue

        # Bmax over defined candidates
        best_eta = None
        for s in candidates:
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

    # Pool selected tiles
    pooled = [0.0] * B
    for idx in selected_tiles:
        for i in range(B):
            pooled[i] += tiles[idx]['counts'][i]

    if not selected_tiles:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': pooled,
        }

    # Otsu on pooled histogram
    best_eta = None
    for s in candidates:
        eta = compute_eta(pooled, s)
        if eta is not None:
            if best_eta is None or eta > best_eta:
                best_eta = eta

    if best_eta is None:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': pooled,
        }

    # Smallest s with eta >= best_eta - 1e-12
    split_index = None
    for s in candidates:
        eta = compute_eta(pooled, s)
        if eta is not None and eta >= best_eta - 1e-12:
            split_index = s
            break

    criterion = compute_eta(pooled, split_index)

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': split_index,
        'threshold': bin_edges[split_index + 1],
        'criterion': criterion,
        'pooled_histogram_counts': pooled,
    }


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county_mask = inputs['county_mask']
    jrc_waterclass = inputs['jrc_waterclass']
    jrc_valid_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    wt = cfg['window_transform']
    tile_size = cfg['tile_size']
    n_side = cfg['width'] // tile_size  # 8
    bmax_cutoff = cfg['bmax_cutoff']
    threshold_range = cfg['threshold_range']
    hmin = cfg['histogram']['min']
    hmax = cfg['histogram']['max']
    nbins = cfg['histogram']['bins']

    bin_edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]

    # Load Sentinel-1 VV images (already dB)
    pre_vv = ee.Image(cfg['pre_id']).select('VV')
    post_vv = ee.Image(cfg['post_id']).select('VV')

    # County-masked versions for reductions
    pre_masked = pre_vv.updateMask(county_mask)
    post_masked = post_vv.updateMask(county_mask)

    date_results = {}

    for date_key, masked_img in [('pre', pre_masked), ('post', post_masked)]:
        tiles_data = []
        tile_valid_pixels = []

        for i in range(n_side):
            for j in range(n_side):
                # Tile rectangle in projected coordinates
                x_min = wt[2] + j * tile_size * wt[0]
                y_max = wt[5] + i * tile_size * wt[4]
                x_max = wt[2] + (j + 1) * tile_size * wt[0]
                y_min = wt[5] + (i + 1) * tile_size * wt[4]

                geom = ee.Geometry.Rectangle(
                    [x_min, y_min, x_max, y_max],
                    proj=ee.Projection(crs),
                    geodesic=False,
                )

                red_args = {
                    'geometry': geom,
                    'crs': crs,
                    'crsTransform': wt,
                    'maxPixels': cfg['max_pixels'],
                    'tileScale': cfg['tile_scale'],
                    'bestEffort': False,
                }

                # Fixed histogram reduction
                hist_raw = masked_img.reduceRegion(
                    reducer=ee.Reducer.fixedHistogram(
                        hmin, hmax, nbins, False
                    ).unweighted(),
                    **red_args,
                ).getInfo()

                raw = hist_raw.get('VV') if hist_raw else None

                counts = [0.0] * nbins
                if raw:
                    for pair in raw:
                        left = pair[0]
                        cnt = pair[1]
                        bidx = int(round((left - hmin) * nbins / (hmax - hmin)))
                        if 0 <= bidx < nbins:
                            counts[bidx] = float(cnt)

                # Valid pixel count (unweighted, all valid values)
                cnt_raw = masked_img.reduceRegion(
                    reducer=ee.Reducer.count(),
                    **red_args,
                ).getInfo()

                vp = int(cnt_raw.get('VV', 0)) if cnt_raw else 0

                tiles_data.append({
                    'counts': counts,
                    'valid_pixels': vp,
                    'tile_pixels': tile_size * tile_size,
                })
                tile_valid_pixels.append(vp)

        res = bmax_otsu(bin_edges, tiles_data, bmax_cutoff, threshold_range)
        res['tile_valid_pixels'] = tile_valid_pixels
        date_results[date_key] = res

    # JRC derived masks (fully unmasked 0/1 images)
    wc = jrc_waterclass
    obs = jrc_valid_obs

    jrc_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0).unmask(0)))
    )
    permanent = wc.eq(3).unmask(0)

    # Determine per-date status
    pre_ok = date_results['pre']['status'] == 'OK'
    post_ok = date_results['post']['status'] == 'OK'

    # Water images
    if pre_ok:
        t_pre = date_results['pre']['threshold']
        pre_water = pre_vv.lt(t_pre).updateMask(county_mask)
    else:
        pre_water = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if post_ok:
        t_post = date_results['post']['threshold']
        post_water = post_vv.lt(t_post).updateMask(county_mask)
    else:
        post_water = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Flood image
    if pre_ok and post_ok:
        post_w_bin = post_vv.lt(t_post).unmask(0)
        pre_w_bin = pre_vv.lt(t_pre).unmask(0)
        flood_val = post_w_bin.And(pre_w_bin.Not()).And(permanent.Not())
        flood_mask = (
            county_mask.mask()
            .And(pre_vv.mask())
            .And(post_vv.mask())
            .And(jrc_known)
        )
        flood = flood_val.updateMask(flood_mask)
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export all three rasters
    receipts = {}
    receipts['pre_water'] = rio.save_raster(pre_water, 'pre_water')
    receipts['post_water'] = rio.save_raster(post_water, 'post_water')
    receipts['flood'] = rio.save_raster(flood, 'flood')

    # Top-level status
    top_status = 'OK' if (pre_ok and post_ok) else 'NO_BIMODAL_TILE'

    # Sanitize helper for scalar values
    def san(v):
        if v is None:
            return None
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                raise ValueError(f"Non-finite value: {v}")
            return v
        return v

    def san_list(lst):
        return [san(v) for v in lst]

    def to_int_list(lst):
        """Convert pooled histogram counts to non-negative JSON integers."""
        return [int(round(v)) for v in lst]

    result = {
        'status': top_status,
        'pre': {
            'status': date_results['pre']['status'],
            'tile_valid_pixels': [int(v) for v in date_results['pre']['tile_valid_pixels']],
            'tile_bmax': san_list(date_results['pre']['tile_bmax']),
            'selected_tiles': [int(v) for v in date_results['pre']['selected_tiles']],
            'split_index': san(date_results['pre']['split_index']),
            'threshold': san(date_results['pre']['threshold']),
            'criterion': san(date_results['pre']['criterion']),
            'pooled_histogram_counts': to_int_list(date_results['pre']['pooled_histogram_counts']),
        },
        'post': {
            'status': date_results['post']['status'],
            'tile_valid_pixels': [int(v) for v in date_results['post']['tile_valid_pixels']],
            'tile_bmax': san_list(date_results['post']['tile_bmax']),
            'selected_tiles': [int(v) for v in date_results['post']['selected_tiles']],
            'split_index': san(date_results['post']['split_index']),
            'threshold': san(date_results['post']['threshold']),
            'criterion': san(date_results['post']['criterion']),
            'pooled_histogram_counts': to_int_list(date_results['post']['pooled_histogram_counts']),
        },
        'outputs': receipts,
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )
    print('DONE', top_status)


if __name__ == '__main__':
    main()
