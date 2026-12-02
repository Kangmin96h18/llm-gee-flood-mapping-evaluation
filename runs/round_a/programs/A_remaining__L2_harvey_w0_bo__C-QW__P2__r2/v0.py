import json
from pathlib import Path
import ee
import runner_io_main


def bmax_otsu(payload):
    """Pure Bmax-Otsu tile selection and thresholding. No GEE, no I/O."""
    bin_edges = payload['bin_edges']
    tiles = payload['tiles']
    bmax_cutoff = payload['bmax_cutoff']
    threshold_range = payload['threshold_range']

    B = len(bin_edges) - 1
    lo, hi = threshold_range

    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    candidates = [s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi]

    tile_bmax = []
    selected_tiles = []

    for tile_idx, tile in enumerate(tiles):
        counts = tile['counts']
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        total_count = sum(counts)
        positive_bins = sum(1 for c in counts if c > 0)

        if total_count == 0 or positive_bins < 2:
            tile_bmax.append(None)
            continue

        mean_all = sum(centres[i] * counts[i] for i in range(B)) / total_count
        sigma_t2 = sum(counts[i] * (centres[i] - mean_all) ** 2 for i in range(B)) / total_count

        best_eta = None
        for s in candidates:
            count0 = sum(counts[:s + 1])
            count1 = total_count - count0
            if count0 == 0 or count1 == 0:
                continue
            p0 = count0 / total_count
            p1 = count1 / total_count
            mean0 = sum(centres[i] * counts[i] for i in range(s + 1)) / count0
            mean1 = sum(centres[i] * counts[i] for i in range(s + 1, B)) / count1
            eta = p0 * p1 * (mean0 - mean1) ** 2 / sigma_t2
            if best_eta is None or eta > best_eta:
                best_eta = eta

        if best_eta is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(best_eta)
            if best_eta > bmax_cutoff:
                selected_tiles.append(tile_idx)

    if not selected_tiles:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': [0] * B
        }

    pooled = [0] * B
    for idx in selected_tiles:
        for i in range(B):
            pooled[i] += tiles[idx]['counts'][i]

    total_pooled = sum(pooled)
    positive_pooled = sum(1 for c in pooled if c > 0)

    if total_pooled == 0 or positive_pooled < 2:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': pooled
        }

    mean_p = sum(centres[i] * pooled[i] for i in range(B)) / total_pooled
    sigma_p = sum(pooled[i] * (centres[i] - mean_p) ** 2 for i in range(B)) / total_pooled

    etas = {}
    for s in candidates:
        c0 = sum(pooled[:s + 1])
        c1 = total_pooled - c0
        if c0 == 0 or c1 == 0:
            continue
        p0 = c0 / total_pooled
        p1 = c1 / total_pooled
        m0 = sum(centres[i] * pooled[i] for i in range(s + 1)) / c0
        m1 = sum(centres[i] * pooled[i] for i in range(s + 1, B)) / c1
        etas[s] = p0 * p1 * (m0 - m1) ** 2 / sigma_p

    if not etas:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': pooled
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
        'criterion': etas[best_s],
        'pooled_histogram_counts': pooled
    }


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_main.get_inputs()

    county_mask = inputs['county_mask']
    jrc_waterclass = inputs['jrc_waterclass']
    jrc_valid_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    tr = cfg['window_transform']
    tile_size = cfg['tile_size']
    n_tiles = cfg['height'] // tile_size
    tile_pixels = tile_size * tile_size
    bmax_cutoff = cfg['bmax_cutoff']
    threshold_range = cfg['threshold_range']
    h_min = cfg['histogram']['min']
    h_max = cfg['histogram']['max']
    h_bins = cfg['histogram']['bins']

    bin_edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]

    pre_vv = ee.Image(cfg['pre_id']).select('VV')
    post_vv = ee.Image(cfg['post_id']).select('VV')

    pre_masked = pre_vv.updateMask(county_mask)
    post_masked = post_vv.updateMask(county_mask)

    red_kw = {
        'crs': crs,
        'crsTransform': tr,
        'maxPixels': cfg['max_pixels'],
        'tileScale': cfg['tile_scale'],
        'bestEffort': False
    }

    hist_reducer = ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()
    count_reducer = ee.Reducer.count()

    dates_data = {}
    tiles_raw = {}

    for date_key, masked_img in [('pre', pre_masked), ('post', post_masked)]:
        tiles_info = []
        for i in range(n_tiles):
            for j in range(n_tiles):
                left = tr[2] + j * tile_size * tr[0]
                right = tr[2] + (j + 1) * tile_size * tr[0]
                top = tr[5] + i * tile_size * tr[4]
                bottom = tr[5] + (i + 1) * tile_size * tr[4]

                geom = ee.Geometry.Rectangle(
                    [left, bottom, right, top],
                    proj=ee.Projection(crs),
                    geodesic=False
                )

                hist_raw = masked_img.reduceRegion(
                    reducer=hist_reducer, geometry=geom, **red_kw
                ).getInfo()

                counts = [0] * h_bins
                hh = hist_raw.get('VV') if hist_raw else None
                if hh:
                    for pair in hh:
                        idx = int(round((pair[0] - h_min) * h_bins / (h_max - h_min)))
                        if 0 <= idx < h_bins:
                            counts[idx] = pair[1]

                cnt_raw = masked_img.reduceRegion(
                    reducer=count_reducer, geometry=geom, **red_kw
                ).getInfo()
                vp = int(cnt_raw.get('VV', 0)) if cnt_raw else 0

                tiles_info.append({
                    'counts': counts,
                    'valid_pixels': vp,
                    'tile_pixels': tile_pixels
                })

        tiles_raw[date_key] = tiles_info
        payload = {
            'bin_edges': bin_edges,
            'tiles': tiles_info,
            'bmax_cutoff': bmax_cutoff,
            'threshold_range': threshold_range
        }
        dates_data[date_key] = bmax_otsu(payload)

    # JRC masks
    wc = jrc_waterclass
    obs = jrc_valid_obs
    in_123 = wc.gte(1).And(wc.lte(3)).unmask(0)
    wc_masked_flag = wc.mask().Not()
    obs_gt0 = obs.gt(0).unmask(0)
    jrc_known = in_123.Or(wc_masked_flag.And(obs_gt0))
    permanent = wc.eq(3).unmask(0)

    pre_ok = dates_data['pre']['status'] == 'OK'
    post_ok = dates_data['post']['status'] == 'OK'

    # Water images
    if pre_ok:
        pre_water = pre_vv.lt(dates_data['pre']['threshold']).updateMask(county_mask)
    else:
        pre_water = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if post_ok:
        post_water = post_vv.lt(dates_data['post']['threshold']).updateMask(county_mask)
    else:
        post_water = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Flood
    if pre_ok and post_ok:
        pre_w = pre_vv.lt(dates_data['pre']['threshold'])
        post_w = post_vv.lt(dates_data['post']['threshold'])
        flood = post_w.And(pre_w.Not()).And(permanent.Not())
        flood_valid = county_mask.And(pre_vv.mask()).And(post_vv.mask()).And(jrc_known)
        flood = flood.updateMask(flood_valid)
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export
    outputs = {}
    outputs['pre_water'] = runner_io_main.save_raster(pre_water, 'pre_water')
    outputs['post_water'] = runner_io_main.save_raster(post_water, 'post_water')
    outputs['flood'] = runner_io_main.save_raster(flood, 'flood')

    # Build result.json
    top_status = 'OK' if (pre_ok and post_ok) else 'NO_BIMODAL_TILE'

    def build_date(dk):
        d = dates_data[dk]
        traw = tiles_raw[dk]
        pooled = d['pooled_histogram_counts']
        pooled_out = [int(c) if isinstance(c, float) and c == int(c) else c for c in pooled]
        return {
            'status': d['status'],
            'tile_valid_pixels': [int(t['valid_pixels']) for t in traw],
            'tile_bmax': [float(x) if x is not None else None for x in d['tile_bmax']],
            'selected_tiles': [int(x) for x in d['selected_tiles']],
            'split_index': int(d['split_index']) if d['split_index'] is not None else None,
            'threshold': float(d['threshold']) if d['threshold'] is not None else None,
            'criterion': float(d['criterion']) if d['criterion'] is not None else None,
            'pooled_histogram_counts': pooled_out
        }

    result_json = {
        'status': top_status,
        'pre': build_date('pre'),
        'post': build_date('post'),
        'outputs': outputs
    }

    Path('result.json').write_text(
        json.dumps(result_json, allow_nan=False), encoding='utf-8'
    )
    print('DONE', top_status)


if __name__ == '__main__':
    main()
