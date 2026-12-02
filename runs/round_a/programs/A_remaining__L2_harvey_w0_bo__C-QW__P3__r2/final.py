import json
from pathlib import Path
import ee
import runner_io_main as rio


def bmax_otsu(payload):
    """Pure Bmax-Otsu function. No GEE, no I/O."""
    bin_edges = payload['bin_edges']
    tiles = payload['tiles']
    bmax_cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']

    B = len(bin_edges) - 1
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Candidate splits: s = 0..B-2 where lo <= edge[s+1] <= hi
    candidates = [s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi]

    def compute_etas(counts):
        """Return dict s->eta for defined candidates, or None if histogram undefined."""
        total = sum(counts)
        if total == 0:
            return None
        positive_bins = sum(1 for c in counts if c > 0)
        if positive_bins < 2:
            return None
        mean = sum(counts[i] * centres[i] for i in range(B)) / total
        variance = sum(counts[i] * (centres[i] - mean) ** 2 for i in range(B)) / total
        # variance > 0 guaranteed by >=2 positive bins with distinct centres
        etas = {}
        for s in candidates:
            c0 = sum(counts[:s + 1])
            c1 = sum(counts[s + 1:])
            if c0 == 0 or c1 == 0:
                continue
            p0 = c0 / total
            p1 = c1 / total
            m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / c0
            m1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / c1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            etas[s] = eta
        return etas

    tile_bmax = []
    selected_tiles = []
    pooled_counts = [0.0] * B

    for idx, tile in enumerate(tiles):
        counts = tile['counts']
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        # Eligibility: at least half valid
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts)
        if etas is None or len(etas) == 0:
            tile_bmax.append(None)
            continue

        bmax_val = max(etas.values())
        tile_bmax.append(bmax_val)

        if bmax_val > bmax_cutoff:
            selected_tiles.append(idx)
            for i in range(B):
                pooled_counts[i] += counts[i]

    if not selected_tiles:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None
        }

    # Otsu on pooled histogram
    etas = compute_etas(pooled_counts)
    if etas is None or len(etas) == 0:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None
        }

    eta_max = max(etas.values())
    best_s = None
    for s in candidates:
        if s in etas and etas[s] >= eta_max - 1e-12:
            best_s = s
            break

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': best_s,
        'threshold': bin_edges[best_s + 1],
        'criterion': etas[best_s]
    }


def make_tile_rect(cfg, tile_row, tile_col, tile_size):
    tr = cfg['window_transform']
    a, b, c, d, e, f = tr
    x_min = a * (tile_col * tile_size) + c
    x_max = a * ((tile_col + 1) * tile_size) + c
    y_max = e * (tile_row * tile_size) + f
    y_min = e * ((tile_row + 1) * tile_size) + f
    return ee.Geometry.Rectangle([x_min, y_min, x_max, y_max],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def reduction_kwargs(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': cfg['max_pixels'],
        'tileScale': cfg['tile_scale'],
        'bestEffort': False
    }


def clean_val(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v
    # numpy scalars
    try:
        import numpy as np
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
    except ImportError:
        pass
    return v


def clean_list(lst):
    return [clean_val(x) for x in lst]


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    jrc_wc = inputs['jrc_waterclass']
    jrc_obs = inputs['jrc_valid_obs']

    tile_size = cfg['tile_size']
    n_tiles = cfg['width'] // tile_size  # 8
    tile_pixels = tile_size * tile_size  # 262144

    hist_min = cfg['histogram']['min']
    hist_max = cfg['histogram']['max']
    hist_bins = cfg['histogram']['bins']

    # Load VV images masked by county
    vv = {}
    for date in ('pre', 'post'):
        img = ee.Image(cfg[date + '_id']).select('VV').toDouble()
        vv[date] = img.updateMask(county)

    # Build bin edges
    bin_edges = [hist_min + i * (hist_max - hist_min) / hist_bins for i in range(hist_bins + 1)]

    date_results = {}

    for date in ('pre', 'post'):
        tiles_data = []
        tile_valid_pixels = []

        for i in range(n_tiles):
            for j in range(n_tiles):
                rect = make_tile_rect(cfg, i, j, tile_size)
                rkw = reduction_kwargs(cfg, rect)

                # Histogram reduction
                hist_result = vv[date].reduceRegion(
                    reducer=ee.Reducer.fixedHistogram(hist_min, hist_max, hist_bins, False).unweighted(),
                    **rkw
                ).getInfo()

                raw_hist = hist_result.get('VV') if hist_result else None

                counts = [0] * hist_bins
                if raw_hist:
                    bin_width = (hist_max - hist_min) / hist_bins
                    for left_edge, count in raw_hist:
                        bin_idx = int(round((left_edge - hist_min) / bin_width))
                        if 0 <= bin_idx < hist_bins:
                            counts[bin_idx] = count

                # Valid pixels count (unweighted count of unmasked pixels)
                count_result = vv[date].reduceRegion(
                    reducer=ee.Reducer.count().unweighted(),
                    **rkw
                ).getInfo()

                valid_px = int(count_result.get('VV', 0) or 0) if count_result else 0

                tiles_data.append({
                    'counts': counts,
                    'valid_pixels': valid_px,
                    'tile_pixels': tile_pixels
                })
                tile_valid_pixels.append(valid_px)

        payload = {
            'bin_edges': bin_edges,
            'tiles': tiles_data,
            'bmax_cutoff': cfg['bmax_cutoff'],
            'threshold_range': cfg['threshold_range']
        }

        result = bmax_otsu(payload)

        # Compute pooled histogram counts from selected tiles
        pooled_counts = [0] * hist_bins
        for idx in result['selected_tiles']:
            for b in range(hist_bins):
                pooled_counts[b] += tiles_data[idx]['counts'][b]

        date_results[date] = {
            'status': result['status'],
            'tile_valid_pixels': tile_valid_pixels,
            'tile_bmax': result['tile_bmax'],
            'selected_tiles': result['selected_tiles'],
            'split_index': result['split_index'],
            'threshold': result['threshold'],
            'criterion': result['criterion'],
            'pooled_histogram_counts': pooled_counts
        }

    # JRC masks
    # known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    wc_123 = jrc_wc.eq(1).Or(jrc_wc.eq(2)).Or(jrc_wc.eq(3)).unmask(0)
    wc_masked_obs = jrc_wc.mask().Not().And(jrc_obs.gt(0).unmask(0))
    known = wc_123.Or(wc_masked_obs)
    permanent = jrc_wc.eq(3).unmask(0)

    # Water classification
    water_images = {}
    for date in ('pre', 'post'):
        dr = date_results[date]
        if dr['status'] == 'OK':
            water_images[date] = vv[date].lt(dr['threshold'])
        else:
            # Entirely masked image
            water_images[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Flood
    pre_ok = date_results['pre']['status'] == 'OK'
    post_ok = date_results['post']['status'] == 'OK'

    if pre_ok and post_ok:
        flood = (water_images['post']
                 .And(water_images['pre'].Not())
                 .And(permanent.Not())
                 .updateMask(known))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export all three rasters
    outputs = {}
    outputs['pre_water'] = rio.save_raster(water_images['pre'], 'pre_water')
    outputs['post_water'] = rio.save_raster(water_images['post'], 'post_water')
    outputs['flood'] = rio.save_raster(flood, 'flood')

    # Top-level status
    all_exports_ok = all(
        isinstance(outputs[k], dict) and outputs[k].get('status') == 'completed'
        for k in ('pre_water', 'post_water', 'flood')
    )
    both_ok = pre_ok and post_ok
    top_status = 'OK' if (both_ok and all_exports_ok) else 'NO_BIMODAL_TILE'

    # Build result.json
    result_json = {
        'status': top_status,
        'pre': {
            'status': date_results['pre']['status'],
            'tile_valid_pixels': clean_list(date_results['pre']['tile_valid_pixels']),
            'tile_bmax': clean_list(date_results['pre']['tile_bmax']),
            'selected_tiles': clean_list(date_results['pre']['selected_tiles']),
            'split_index': clean_val(date_results['pre']['split_index']),
            'threshold': clean_val(date_results['pre']['threshold']),
            'criterion': clean_val(date_results['pre']['criterion']),
            'pooled_histogram_counts': clean_list(date_results['pre']['pooled_histogram_counts'])
        },
        'post': {
            'status': date_results['post']['status'],
            'tile_valid_pixels': clean_list(date_results['post']['tile_valid_pixels']),
            'tile_bmax': clean_list(date_results['post']['tile_bmax']),
            'selected_tiles': clean_list(date_results['post']['selected_tiles']),
            'split_index': clean_val(date_results['post']['split_index']),
            'threshold': clean_val(date_results['post']['threshold']),
            'criterion': clean_val(date_results['post']['criterion']),
            'pooled_histogram_counts': clean_list(date_results['post']['pooled_histogram_counts'])
        },
        'outputs': outputs
    }

    Path('result.json').write_text(
        json.dumps(result_json, allow_nan=False), encoding='utf-8')

    print('DONE', top_status)


if __name__ == '__main__':
    main()
