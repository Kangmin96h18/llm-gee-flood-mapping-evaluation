"""L2 tile-based Bmax-Otsu pre/post flood workflow.

Module top level holds the pure function ``bmax_otsu`` (no GEE, no file/network
I/O).  The GEE workflow lives behind ``if __name__ == "__main__":``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


# --------------------------------------------------------------------------- #
# pure part                                                                    #
# --------------------------------------------------------------------------- #

def _tile_fields(tile, n_bins):
    """Extract (counts, valid_pixels, tile_pixels) from one tile entry."""
    if isinstance(tile, dict):
        counts = tile.get('counts')
        if counts is None:
            counts = tile.get('histogram_counts')
        if counts is None:
            counts = tile.get('histogram')
        valid_pixels = tile.get('valid_pixels')
        if valid_pixels is None:
            valid_pixels = tile.get('valid')
        tile_pixels = tile.get('tile_pixels')
        if tile_pixels is None:
            tile_pixels = tile.get('pixels')
        if counts is None or valid_pixels is None or tile_pixels is None:
            raise ValueError('tile entry is missing counts/valid_pixels/tile_pixels')
    else:
        seq = list(tile)
        if len(seq) < 3:
            raise ValueError('tile entry must supply counts, valid_pixels, tile_pixels')
        counts, valid_pixels, tile_pixels = seq[0], seq[1], seq[2]
    counts = [float(c) for c in counts]
    if len(counts) != n_bins:
        raise ValueError('tile counts length does not match the number of bins')
    for c in counts:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError('counts must be finite and nonnegative')
    vp = float(valid_pixels)
    tp = float(tile_pixels)
    if not (math.isfinite(vp) and math.isfinite(tp)):
        raise ValueError('valid_pixels/tile_pixels must be finite')
    if tp <= 0.0:
        raise ValueError('tile_pixels must be > 0')
    if vp < 0.0 or vp > tp:
        raise ValueError('valid_pixels must satisfy 0 <= valid_pixels <= tile_pixels')
    return counts, vp, tp


def _etas(counts, centres, candidates):
    """{split: eta} for the defined candidate splits, or None when eta is undefined."""
    total = math.fsum(counts)
    if not math.isfinite(total) or total <= 0.0:
        return None
    positive = 0
    for c in counts:
        if c > 0.0:
            positive += 1
    if positive < 2:
        return None
    sum_x = math.fsum(c * x for c, x in zip(counts, centres))
    mean = sum_x / total
    var = math.fsum(c * (x - mean) * (x - mean) for c, x in zip(counts, centres)) / total
    if not math.isfinite(var) or var <= 0.0:
        return None
    cand = set(candidates)
    out = {}
    cum_c = 0.0
    cum_x = 0.0
    for s in range(len(counts) - 1):
        cum_c += counts[s]
        cum_x += counts[s] * centres[s]
        if s not in cand:
            continue
        w0 = cum_c
        w1 = total - cum_c
        if w0 <= 0.0 or w1 <= 0.0:
            continue  # candidate undefined: one class has total count 0
        m0 = cum_x / w0
        m1 = (sum_x - cum_x) / w1
        eta = (w0 / total) * (w1 / total) * (m0 - m1) * (m0 - m1) / var
        if math.isfinite(eta):
            out[s] = eta
    return out


def bmax_otsu(payload):
    """Tile Bmax screening plus pooled Otsu split.  Pure: no GEE, no I/O."""
    if not isinstance(payload, dict):
        raise TypeError('bmax_otsu expects a dict payload')

    edges_raw = payload.get('bin_edges')
    if edges_raw is None:
        edges_raw = payload.get('edges')
    if edges_raw is None:
        raise ValueError('payload needs bin_edges')
    edges = [float(e) for e in edges_raw]
    n_bins = len(edges) - 1
    if n_bins < 1:
        raise ValueError('bin_edges must hold B+1 edges with B >= 1')
    for k in range(n_bins):
        if not (math.isfinite(edges[k]) and math.isfinite(edges[k + 1])):
            raise ValueError('bin_edges must be finite')
        if not edges[k] < edges[k + 1]:
            raise ValueError('bin_edges must be strictly increasing')

    tiles_raw = payload.get('tiles')
    if tiles_raw is None:
        raise ValueError('payload needs tiles')
    tiles = list(tiles_raw)
    if not tiles:
        raise ValueError('tiles must be non-empty')

    cutoff = payload.get('bmax_cutoff')
    if cutoff is None:
        cutoff = payload.get('cutoff')
    if cutoff is None:
        raise ValueError('payload needs bmax_cutoff')
    cutoff = float(cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError('bmax_cutoff must satisfy 0 < bmax_cutoff < 1')

    thr_range = payload.get('threshold_range')
    if thr_range is None:
        raise ValueError('payload needs threshold_range')
    lo = float(thr_range[0])
    hi = float(thr_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError('threshold_range must be finite')
    if lo > hi:
        raise ValueError('threshold_range must satisfy lo <= hi')

    centres = [(edges[k] + edges[k + 1]) / 2.0 for k in range(n_bins)]
    candidates = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    tile_counts = []
    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        counts, valid_pixels, tile_pixels = _tile_fields(tile, n_bins)
        tile_counts.append(counts)
        bmax = None
        if (2.0 * valid_pixels) >= tile_pixels:      # eligibility: >= half valid
            etas = _etas(counts, centres, candidates)
            if etas:
                bmax = max(etas.values())
        tile_bmax.append(None if bmax is None else float(bmax))
        if bmax is not None and bmax > cutoff:       # strictly greater
            selected.append(int(index))

    no_result = {
        'status': 'NO_BIMODAL_TILE',
        'tile_bmax': tile_bmax,
        'selected_tiles': [],
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }
    if not selected:
        return no_result

    pooled = [math.fsum(tile_counts[k][i] for k in selected) for i in range(n_bins)]
    etas = _etas(pooled, centres, candidates)
    if not etas:
        return no_result
    eta_max = max(etas.values())
    split = min(s for s in sorted(etas) if etas[s] >= eta_max - 1e-12)
    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(k) for k in selected],
        'split_index': int(split),
        'threshold': float(edges[split + 1]),
        'criterion': float(etas[split]),
    }


# --------------------------------------------------------------------------- #
# helpers used by the main flow (JSON sanitation / parsing only, still no GEE) #
# --------------------------------------------------------------------------- #

def _json_number(value):
    f = float(value)
    if not math.isfinite(f):
        raise ValueError('non-finite value cannot be written to JSON')
    if f.is_integer() and abs(f) < 2.0 ** 53:
        return int(f)
    return f


def _clean(value):
    """Recursively convert to plain JSON-safe Python types (no NaN/Infinity)."""
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError('non-finite value cannot be written to JSON')
        return f
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if hasattr(value, 'tolist'):
        return _clean(value.tolist())
    if hasattr(value, 'item'):
        return _clean(value.item())
    raise TypeError('cannot serialize object of type %s' % type(value).__name__)


def _hist_to_counts(raw, hmin, hmax, n_bins):
    """Turn a fixedHistogram result into n_bins counts (missing/empty -> zeros)."""
    counts = [0.0] * n_bins
    if raw is None:
        return counts
    if isinstance(raw, dict):
        values = list(raw.values())
        raw = values[0] if values else None
        if raw is None:
            return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError('malformed histogram result')
    if len(raw) == 0:
        return counts
    width = (hmax - hmin) / n_bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError('malformed histogram entry')
        left, count = entry[0], entry[1]
        if left is None or count is None:
            raise ValueError('malformed histogram entry')
        if not isinstance(left, (int, float)) or not isinstance(count, (int, float)):
            raise ValueError('malformed histogram entry')
        index = int(round((float(left) - hmin) / width))
        if index < 0 or index >= n_bins:
            raise ValueError('histogram bin edge outside the fixed range')
        value = float(count)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError('malformed histogram count')
        counts[index] += value
    return counts


# --------------------------------------------------------------------------- #
# GEE workflow                                                                 #
# --------------------------------------------------------------------------- #

def _tile_rect(ee, cfg, row, col, tile_size):
    tr = cfg['window_transform']
    x0 = tr[2] + col * tile_size * tr[0] + row * tile_size * tr[1]
    x1 = tr[2] + (col + 1) * tile_size * tr[0] + row * tile_size * tr[1]
    y0 = tr[5] + col * tile_size * tr[3] + row * tile_size * tr[4]
    y1 = tr[5] + col * tile_size * tr[3] + (row + 1) * tile_size * tr[4]
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg['crs']), geodesic=False)


def _reduce_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg.get('max_pixels', 100000000)),
        'tileScale': int(cfg.get('tile_scale', 4)),
        'bestEffort': False,
    }


def _tile_statistics(ee, cfg, image, valid_image, rects, hist_reducer, count_reducer,
                     hmin, hmax, n_bins, chunk=8):
    """Per-tile fixedHistogram counts and unweighted valid-pixel counts."""
    n_tiles = len(rects)
    arguments = [_reduce_args(cfg, r) for r in rects]
    hist_objects = [image.reduceRegion(reducer=hist_reducer, **a).get('VV') for a in arguments]
    count_objects = [valid_image.reduceRegion(reducer=count_reducer, **a).get('valid')
                     for a in arguments]
    counts = []
    valid_pixels = []
    start = 0
    while start < n_tiles:
        stop = min(n_tiles, start + chunk)
        batch_hist = None
        batch_valid = None
        try:
            info = ee.List([ee.List(hist_objects[start:stop]),
                            ee.List(count_objects[start:stop])]).getInfo()
            if (isinstance(info, (list, tuple)) and len(info) == 2
                    and len(info[0]) == stop - start and len(info[1]) == stop - start):
                batch_hist = list(info[0])
                batch_valid = list(info[1])
        except Exception as exc:            # fall back to one request per tile
            print('batch reduction failed (%s); retrying tile by tile' % exc, flush=True)
        if batch_hist is None:
            batch_hist = [hist_objects[k].getInfo() for k in range(start, stop)]
            batch_valid = [count_objects[k].getInfo() for k in range(start, stop)]
        for offset in range(stop - start):
            counts.append(_hist_to_counts(batch_hist[offset], hmin, hmax, n_bins))
            value = batch_valid[offset]
            valid_pixels.append(0 if value is None else int(round(float(value))))
        print('  tiles %d..%d reduced' % (start, stop - 1), flush=True)
        start = stop
    return counts, valid_pixels


def main():
    import ee
    import runner_io_s24 as rio

    inputs = rio.get_inputs()                       # initialises the project
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    county = inputs['county_mask']
    hist_cfg = cfg.get('histogram') or {}
    hmin = float(hist_cfg.get('min', -40))
    hmax = float(hist_cfg.get('max', 10))
    n_bins = int(hist_cfg.get('bins', 256))
    tile_size = int(cfg.get('tile_size', 512))
    n_rows = int(cfg['height']) // tile_size
    n_cols = int(cfg['width']) // tile_size
    n_tiles = n_rows * n_cols
    tile_pixels = tile_size * tile_size
    bmax_cutoff = float(cfg.get('bmax_cutoff', 0.65))
    threshold_range = [float(v) for v in cfg.get('threshold_range', [-30.0, -5.0])]

    bin_edges = [hmin + i * (hmax - hmin) / n_bins for i in range(n_bins + 1)]
    rects = [_tile_rect(ee, cfg, i, j, tile_size)
             for i in range(n_rows) for j in range(n_cols)]

    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, n_bins, False).unweighted()
    count_reducer = ee.Reducer.sum().unweighted()

    masked_county_images = {}
    date_results = {}
    for date in ('pre', 'post'):
        print('reducing %s scene tiles' % date, flush=True)
        vv = ee.Image(cfg[date + '_id']).select('VV').toDouble().rename('VV')
        image = vv.updateMask(county)               # keep the observation mask
        valid_image = image.multiply(0).add(1).rename('valid')
        masked_county_images[date] = image
        counts, valid_pixels = _tile_statistics(
            ee, cfg, image, valid_image, rects, hist_reducer, count_reducer,
            hmin, hmax, n_bins)
        payload = {
            'bin_edges': bin_edges,
            'tiles': [{'counts': counts[t],
                       'valid_pixels': int(valid_pixels[t]),
                       'tile_pixels': int(tile_pixels)} for t in range(n_tiles)],
            'bmax_cutoff': bmax_cutoff,
            'threshold_range': threshold_range,
        }
        outcome = bmax_otsu(payload)
        selected = [int(k) for k in outcome['selected_tiles']]
        pooled = [0.0] * n_bins
        for k in selected:
            tile_counts = counts[k]
            for b in range(n_bins):
                pooled[b] += tile_counts[b]
        date_results[date] = {
            'status': str(outcome['status']),
            'tile_valid_pixels': [int(v) for v in valid_pixels],
            'tile_bmax': [None if v is None else float(v) for v in outcome['tile_bmax']],
            'selected_tiles': selected,
            'split_index': None if outcome['split_index'] is None else int(outcome['split_index']),
            'threshold': None if outcome['threshold'] is None else float(outcome['threshold']),
            'criterion': None if outcome['criterion'] is None else float(outcome['criterion']),
            'pooled_histogram_counts': [_json_number(v) for v in pooled],
        }
        print('%s -> %s threshold=%s selected=%d' % (date, outcome['status'],
                                                     outcome['threshold'], len(selected)),
              flush=True)

    # ---- JRC masks -------------------------------------------------------
    water_class = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']
    explicit = water_class.eq(1).Or(water_class.eq(2)).Or(water_class.eq(3)).unmask(0)
    observed_while_masked = water_class.mask().Not().And(valid_obs.unmask(0).gt(0))
    known = explicit.Or(observed_while_masked).unmask(0)
    permanent = water_class.eq(3).unmask(0)

    # ---- water / flood ---------------------------------------------------
    fully_masked = ee.Image.constant(1).updateMask(ee.Image.constant(0))
    waters = {}
    for date in ('pre', 'post'):
        result = date_results[date]
        if result['status'] == 'OK' and result['threshold'] is not None:
            waters[date] = masked_county_images[date].lt(float(result['threshold'])).rename('water')
        else:
            waters[date] = fully_masked.rename('water')

    both_ok = all(date_results[d]['status'] == 'OK' for d in ('pre', 'post'))
    if both_ok:
        flood = (waters['post'].And(waters['pre'].Not()).And(permanent.Not())
                 .updateMask(known).rename('flood'))
    else:
        flood = fully_masked.rename('flood')

    outputs = {
        'pre_water': rio.save_raster(waters['pre'], 'pre_water'),
        'post_water': rio.save_raster(waters['post'], 'post_water'),
        'flood': rio.save_raster(flood, 'flood'),
    }

    exports_done = all(isinstance(r, dict) and r.get('status') == 'completed'
                       for r in outputs.values())
    status = 'OK' if (both_ok and exports_done) else 'NO_BIMODAL_TILE'
    result = {'status': status, 'pre': date_results['pre'],
              'post': date_results['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(_clean(result), allow_nan=False),
                                   encoding='utf-8')
    print('DONE', status, flush=True)


if __name__ == '__main__':
    main()
