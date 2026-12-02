import json
from pathlib import Path
import ee
import runner_io_main as rio


def bmax_otsu(payload):
    """Pure Bmax-Otsu threshold selection. No GEE calls, no I/O."""
    bin_edges = payload['bin_edges']
    tiles = payload['tiles']
    bmax_cutoff = payload['bmax_cutoff']
    lo, hi = payload['threshold_range']

    B = len(bin_edges) - 1
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    candidates = [s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi]

    tile_bmax = []
    selected_tiles = []

    for t_idx, tile in enumerate(tiles):
        counts = tile['counts']
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        total = sum(counts)
        positive_bins = sum(1 for c in counts if c > 0)
        if total == 0 or positive_bins < 2:
            tile_bmax.append(None)
            continue

        mean = sum(centres[i] * counts[i] for i in range(B)) / total
        sigma2 = sum(counts[i] * (centres[i] - mean) ** 2 for i in range(B)) / total

        best_eta = None
        for s in candidates:
            count0 = sum(counts[:s + 1])
            count1 = total - count0
            if count0 == 0 or count1 == 0:
                continue
            m0 = sum(centres[i] * counts[i] for i in range(s + 1)) / count0
            m1 = sum(centres[i] * counts[i] for i in range(s + 1, B)) / count1
            P0 = count0 / total
            P1 = count1 / total
            eta = P0 * P1 * (m0 - m1) ** 2 / sigma2
            if best_eta is None or eta > best_eta:
                best_eta = eta

        if best_eta is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(best_eta)
            if best_eta > bmax_cutoff:
                selected_tiles.append(t_idx)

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

    pooled = [0.0] * B
    for t_idx in selected_tiles:
        for i in range(B):
            pooled[i] += tiles[t_idx]['counts'][i]

    total = sum(pooled)
    positive_bins = sum(1 for c in pooled if c > 0)
    if total == 0 or positive_bins < 2:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': [_to_num(c) for c in pooled]
        }

    mean = sum(centres[i] * pooled[i] for i in range(B)) / total
    sigma2 = sum(pooled[i] * (centres[i] - mean) ** 2 for i in range(B)) / total

    best_eta = None
    for s in candidates:
        count0 = sum(pooled[:s + 1])
        count1 = total - count0
        if count0 == 0 or count1 == 0:
            continue
        m0 = sum(centres[i] * pooled[i] for i in range(s + 1)) / count0
        m1 = sum(centres[i] * pooled[i] for i in range(s + 1, B)) / count1
        P0 = count0 / total
        P1 = count1 / total
        eta = P0 * P1 * (m0 - m1) ** 2 / sigma2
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
            'pooled_histogram_counts': [_to_num(c) for c in pooled]
        }

    final_s = None
    final_criterion = None
    for s in candidates:
        count0 = sum(pooled[:s + 1])
        count1 = total - count0
        if count0 == 0 or count1 == 0:
            continue
        m0 = sum(centres[i] * pooled[i] for i in range(s + 1)) / count0
        m1 = sum(centres[i] * pooled[i] for i in range(s + 1, B)) / count1
        P0 = count0 / total
        P1 = count1 / total
        eta = P0 * P1 * (m0 - m1) ** 2 / sigma2
        if eta >= best_eta - 1e-12:
            final_s = s
            final_criterion = eta
            break

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': final_s,
        'threshold': bin_edges[final_s + 1],
        'criterion': final_criterion,
        'pooled_histogram_counts': [_to_num(c) for c in pooled]
    }


def _to_num(v):
    if isinstance(v, float) and v == int(v):
        return int(v)
    return v


def _sanitize(val):
    if val is None:
        return None
    if isinstance(val, float):
        if val != val or val == float('inf') or val == float('-inf'):
            return None
        return val
    return val


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']

    crs = cfg['crs']
    tr = cfg['window_transform']
    tile_size = cfg['tile_size']
    bmax_cutoff = cfg['bmax_cutoff']
    threshold_range = cfg['threshold_range']
    max_pixels = cfg['max_pixels']
    tile_scale = cfg['tile_scale']
    hist_min = cfg['histogram']['min']
    hist_max = cfg['histogram']['max']
    hist_bins = cfg['histogram']['bins']

    bin_edges = [hist_min + i * (hist_max - hist_min) / hist_bins
                 for i in range(hist_bins + 1)]

    pre_img = ee.Image(cfg['pre_id']).select('VV')
    post_img = ee.Image(cfg['post_id']).select('VV')
    pre_masked = pre_img.updateMask(county)
    post_masked = post_img.updateMask(county)

    results = {}
    water_images = {}
    tile_valid_pixels_store = {}

    for date, img_masked in [('pre', pre_masked), ('post', post_masked)]:
        tiles_data = []
        tile_vp_list = []

        for i in range(8):
            for j in range(8):
                row_off = tile_size * i
                col_off = tile_size * j

                left = tr[2] + col_off * tr[0]
                top = tr[5] + row_off * tr[4]
                right = left + tile_size * tr[0]
                bottom = top + tile_size * tr[4]

                geom = ee.Geometry.Rectangle(
                    [left, bottom, right, top],
                    proj=ee.Projection(crs),
                    geodesic=False
                )

                red_args = {
                    'geometry': geom,
                    'crs': crs,
                    'crsTransform': tr,
                    'maxPixels': max_pixels,
                    'tileScale': tile_scale,
                    'bestEffort': False
                }

                hist_reducer = ee.Reducer.fixedHistogram(
                    hist_min, hist_max, hist_bins, False).unweighted()
                hist_info = img_masked.reduceRegion(
                    reducer=hist_reducer, **red_args).getInfo()

                raw_hist = hist_info.get('VV') if hist_info else None
                counts = [0] * hist_bins
                if raw_hist:
                    for left_edge, count in raw_hist:
                        idx = int(round((left_edge - hist_min) * hist_bins /
                                        (hist_max - hist_min)))
                        if 0 <= idx < hist_bins:
                            counts[idx] = count

                count_info = img_masked.reduceRegion(
                    reducer=ee.Reducer.count(), **red_args).getInfo()
                valid_pixels = int(count_info.get('VV') or 0) if count_info else 0

                tiles_data.append({
                    'counts': counts,
                    'valid_pixels': valid_pixels,
                    'tile_pixels': tile_size * tile_size
                })
                tile_vp_list.append(valid_pixels)

        payload = {
            'bin_edges': bin_edges,
            'tiles': tiles_data,
            'bmax_cutoff': bmax_cutoff,
            'threshold_range': threshold_range
        }

        result = bmax_otsu(payload)
        results[date] = result
        tile_valid_pixels_store[date] = tile_vp_list

        if result['status'] == 'OK':
            water_images[date] = img_masked.lt(result['threshold'])
        else:
            water_images[date] = img_masked.updateMask(ee.Image.constant(0))

    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    if results['pre']['status'] == 'OK' and results['post']['status'] == 'OK':
        flood = (water_images['post']
                 .And(water_images['pre'].Not())
                 .And(permanent.Not())
                 .updateMask(known))
    else:
        flood = pre_masked.updateMask(ee.Image.constant(0))

    outputs = {}
    outputs['pre_water'] = rio.save_raster(water_images['pre'], 'pre_water')
    outputs['post_water'] = rio.save_raster(water_images['post'], 'post_water')
    outputs['flood'] = rio.save_raster(flood, 'flood')

    top_status = 'OK' if (results['pre']['status'] == 'OK' and
                          results['post']['status'] == 'OK') else 'NO_BIMODAL_TILE'

    def build_date_entry(date):
        res = results[date]
        return {
            'status': res['status'],
            'tile_valid_pixels': [int(v) for v in tile_valid_pixels_store[date]],
            'tile_bmax': [_sanitize(v) for v in res['tile_bmax']],
            'selected_tiles': [int(x) for x in res['selected_tiles']],
            'split_index': int(res['split_index']) if res['split_index'] is not None else None,
            'threshold': float(res['threshold']) if res['threshold'] is not None else None,
            'criterion': float(res['criterion']) if res['criterion'] is not None else None,
            'pooled_histogram_counts': [_to_num(c) for c in res['pooled_histogram_counts']]
        }

    result_json = {
        'status': top_status,
        'pre': build_date_entry('pre'),
        'post': build_date_entry('post'),
        'outputs': outputs
    }

    Path('result.json').write_text(
        json.dumps(result_json, allow_nan=False), encoding='utf-8')
    print('DONE', top_status)


if __name__ == '__main__':
    main()
