import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def bmax_otsu(payload):
    bin_edges = [float(x) for x in payload['bin_edges']]
    tiles = payload['tiles']
    bmax_cutoff = float(payload['bmax_cutoff'])
    lo, hi = float(payload['threshold_range'][0]), float(payload['threshold_range'][1])

    B = len(bin_edges) - 1
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    candidate_splits = [
        s for s in range(B - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    def compute_etas(counts):
        c_list = [float(c) for c in counts]
        total = sum(c_list)
        pos_bins = sum(1 for c in c_list if c > 0.0)
        if total <= 0.0 or pos_bins < 2 or not candidate_splits:
            return None
        mean_t = sum(c * x for c, x in zip(c_list, centres)) / total
        sigma_t2 = sum(c * (x - mean_t) ** 2 for c, x in zip(c_list, centres)) / total
        if sigma_t2 <= 0.0:
            return None

        etas = {}
        for s in candidate_splits:
            n0 = sum(c_list[:s + 1])
            n1 = sum(c_list[s + 1:])
            if n0 <= 0.0 or n1 <= 0.0:
                continue
            p0 = n0 / total
            p1 = n1 / total
            m0 = sum(c_list[i] * centres[i] for i in range(s + 1)) / n0
            m1 = sum(c_list[i] * centres[i] for i in range(s + 1, B)) / n1
            eta = (p0 * p1 * (m0 - m1) ** 2) / sigma_t2
            if math.isfinite(eta):
                etas[s] = float(eta)
        return etas if etas else None

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = compute_etas(tile['counts'])
        if not etas:
            tile_bmax.append(None)
            continue
        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)
        if bmax_val > bmax_cutoff:
            selected_tiles.append(int(idx))

    if not selected_tiles:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    pooled = [0.0] * B
    for idx in selected_tiles:
        t_counts = tiles[idx]['counts']
        for b in range(B):
            pooled[b] += float(t_counts[b])

    pooled_etas = compute_etas(pooled)
    if not pooled_etas:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    eta_max = max(pooled_etas.values())
    best_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
    best_eta = float(pooled_etas[best_s])
    threshold = float(bin_edges[best_s + 1])

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(i) for i in selected_tiles],
        'split_index': int(best_s),
        'threshold': threshold,
        'criterion': best_eta,
    }


def region(cfg, row=0, col=0, size=None):
    size = cfg['width'] if size is None else size
    tr = cfg['window_transform']
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle(
        [left, top - size * 10, left + size * 10, top],
        proj=ee.Projection(cfg['crs']),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg.get('max_pixels', 100000000)),
        'tileScale': int(cfg.get('tile_scale', 4)),
        'bestEffort': False,
    }


def parse_histogram(raw, h_min=-40, h_max=10, h_bins=256):
    counts = [0] * h_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError('Malformed histogram: not a list')
    if len(raw) > h_bins:
        raise ValueError('Malformed histogram: too many bins')
    step = (h_max - h_min) / h_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('Malformed histogram entry')
        left, count = item
        idx = int(round((float(left) - h_min) * h_bins / (h_max - h_min)))
        expected_left = h_min + idx * step
        if idx < 0 or idx >= h_bins or abs(float(left) - expected_left) > 1e-5:
            raise ValueError('Malformed histogram bin edge')
        if idx in seen or count is None or float(count) < 0:
            raise ValueError('Malformed histogram bin count')
        seen.add(idx)
        counts[idx] = int(round(float(count)))
    return counts


def analyse_date(image, cfg):
    h_cfg = cfg.get('histogram', {'min': -40, 'max': 10, 'bins': 256})
    h_min = int(h_cfg.get('min', -40))
    h_max = int(h_cfg.get('max', 10))
    h_bins = int(h_cfg.get('bins', 256))
    tile_size = int(cfg.get('tile_size', 512))
    tile_pixels = tile_size * tile_size

    bin_edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True
    )

    tiles = []
    tile_valid_pixels = []
    for row in range(0, int(cfg['height']), tile_size):
        for col in range(0, int(cfg['width']), tile_size):
            geom = region(cfg, row, col, tile_size)
            res = image.reduceRegion(reducer=reducer, **reduction_args(cfg, geom)).getInfo()
            valid = int(res.get('VV_count') or 0)
            counts = parse_histogram(res.get('VV_histogram'), h_min, h_max, h_bins)
            tile_valid_pixels.append(valid)
            tiles.append({
                'counts': counts,
                'valid_pixels': valid,
                'tile_pixels': tile_pixels,
            })

    payload = {
        'bin_edges': bin_edges,
        'tiles': tiles,
        'bmax_cutoff': float(cfg.get('bmax_cutoff', 0.65)),
        'threshold_range': list(cfg.get('threshold_range', [-30, -5])),
    }
    bo = bmax_otsu(payload)

    selected_tiles = [int(i) for i in bo['selected_tiles']]
    pooled_counts = [0] * h_bins
    for idx in selected_tiles:
        t_counts = tiles[idx]['counts']
        for b in range(h_bins):
            pooled_counts[b] += int(t_counts[b])

    status = bo['status']
    threshold = bo['threshold']
    if status == 'OK' and threshold is not None:
        water = image.lt(float(threshold))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        'status': status,
        'tile_valid_pixels': [int(v) for v in tile_valid_pixels],
        'tile_bmax': [float(x) if x is not None else None for x in bo['tile_bmax']],
        'selected_tiles': selected_tiles,
        'split_index': int(bo['split_index']) if bo['split_index'] is not None else None,
        'threshold': float(threshold) if threshold is not None else None,
        'criterion': float(bo['criterion']) if bo['criterion'] is not None else None,
        'pooled_histogram_counts': [int(c) for c in pooled_counts],
    }
    return date_result, water


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']

    images = {
        date: ee.Image(cfg[date + '_id']).select('VV').toDouble().updateMask(county)
        for date in ('pre', 'post')
    }
    dates, water = {}, {}
    for date in ('pre', 'post'):
        dates[date], water[date] = analyse_date(images[date], cfg)

    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)
    flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)

    outputs = {
        'pre_water': rio.save_raster(water['pre'], 'pre_water'),
        'post_water': rio.save_raster(water['post'], 'post_water'),
        'flood': rio.save_raster(flood, 'flood'),
    }

    both_ok = all(dates[d]['status'] == 'OK' for d in ('pre', 'post'))
    exports_ok = all(
        isinstance(outputs.get(k), dict) and outputs[k].get('status') == 'completed'
        for k in ('pre_water', 'post_water', 'flood')
    )
    top_status = 'OK' if (both_ok and exports_ok) else 'NO_BIMODAL_TILE'

    result = {
        'status': top_status,
        'pre': dates['pre'],
        'post': dates['post'],
        'outputs': outputs,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
