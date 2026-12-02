"""L2: tile-based Bmax/Otsu pre/post flood workflow.

Main flow (behind ``__main__``):
  * county-masked VV for the pre/post Sentinel-1 scenes (observation masks kept),
  * per-tile fixed histogram + unweighted valid-pixel count on the frozen grid,
  * ``bmax_otsu`` selection / pooling / Otsu split (pure, no GEE / no I/O),
  * water / flood rasters exported once each through the supplied helper,
  * ``result.json`` with the required schema.
"""

import json
from pathlib import Path

import ee

import runner_io_main as rio


DEFAULT_TILE_SIZE = 512
DEFAULT_TILE_PIXELS = DEFAULT_TILE_SIZE * DEFAULT_TILE_SIZE


# --------------------------------------------------------------------------- #
# pure numeric helpers (no Earth Engine, no file / network access)
# --------------------------------------------------------------------------- #

def _to_float(value, what):
    """Finite float conversion with a clear failure mode."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError('bad numeric value for %s' % what)
    if f != f or f == float('inf') or f == float('-inf'):
        raise ValueError('non-finite value for %s' % what)
    return f


def _count_out(value):
    """Plain JSON number for a count (integral values as int)."""
    f = _to_float(value, 'count')
    if f.is_integer():
        return int(f)
    return f


def _payload_edges(payload):
    if not isinstance(payload, dict):
        raise TypeError('payload must be a dict')
    edges = payload.get('bin_edges')
    if edges is None:
        edges = payload.get('edges')
    if edges is None:
        raise KeyError('bin_edges')
    vals = [_to_float(e, 'bin edge') for e in edges]
    if len(vals) < 2:
        raise ValueError('payload must supply at least one bin (B >= 1)')
    for i in range(1, len(vals)):
        if not vals[i] > vals[i - 1]:
            raise ValueError('bin edges must be strictly increasing')
    return vals


def _payload_range(payload):
    rng = payload.get('threshold_range')
    if rng is None:
        rng = payload.get('range')
    if rng is not None:
        if isinstance(rng, (list, tuple)):
            if len(rng) != 2:
                raise ValueError('threshold_range must have two entries')
            lo, hi = _to_float(rng[0], 'lo'), _to_float(rng[1], 'hi')
        else:
            raise ValueError('threshold_range must be a pair')
    elif 'lo' in payload and 'hi' in payload:
        lo, hi = _to_float(payload['lo'], 'lo'), _to_float(payload['hi'], 'hi')
    else:
        raise KeyError('threshold_range')
    if lo > hi:
        raise ValueError('threshold_range must satisfy lo <= hi')
    return lo, hi


def _payload_cutoff(payload):
    cutoff = payload.get('bmax_cutoff')
    if cutoff is None:
        cutoff = payload.get('cutoff')
    if cutoff is None:
        raise KeyError('bmax_cutoff')
    return _to_float(cutoff, 'bmax_cutoff')


def _tile_counts(tile, nbins):
    counts = None
    if isinstance(tile, dict):
        for key in ('counts', 'histogram_counts', 'hist_counts', 'histogram'):
            if key in tile and tile[key] is not None:
                counts = tile[key]
                break
    elif isinstance(tile, (list, tuple)):
        counts = tile
    if counts is None:
        raise ValueError('tile without histogram counts')
    if not isinstance(counts, (list, tuple)):
        raise ValueError('tile counts must be a sequence')
    out = []
    for c in counts:
        f = _to_float(c, 'bin count')
        if f < 0:
            raise ValueError('bin counts must be non-negative')
        out.append(f)
    if len(out) != nbins:
        raise ValueError('tile count length does not match bin edges')
    return out


def _tile_valid_pixels(tile, payload):
    value = None
    if isinstance(tile, dict):
        for key in ('valid_pixels', 'valid', 'n_valid'):
            if key in tile and tile[key] is not None:
                value = tile[key]
                break
    if value is None:
        if isinstance(payload, dict) and payload.get('valid_pixels') is not None:
            value = payload['valid_pixels']
        else:
            raise ValueError('tile without valid_pixels')
    f = _to_float(value, 'valid_pixels')
    if f < 0:
        raise ValueError('valid_pixels must be non-negative')
    return int(round(f))


def _tile_total_pixels(tile, payload):
    value = None
    if isinstance(tile, dict):
        for key in ('tile_pixels', 'pixels', 'total_pixels'):
            if key in tile and tile[key] is not None:
                value = tile[key]
                break
    if value is None:
        if isinstance(payload, dict) and payload.get('tile_pixels') is not None:
            value = payload['tile_pixels']
        else:
            value = DEFAULT_TILE_PIXELS
    f = _to_float(value, 'tile_pixels')
    if f <= 0:
        raise ValueError('tile_pixels must be positive')
    return int(round(f))


def _eta_curve(counts, centres, candidates):
    """[(split_index, eta or None)] for every candidate split."""
    nbins = len(counts)
    total = 0.0
    weighted = 0.0
    positive = 0
    for i in range(nbins):
        c = counts[i]
        total += c
        weighted += c * centres[i]
        if c > 0:
            positive += 1

    if total <= 0.0 or positive < 2:
        return [(s, None) for s in candidates]

    mean = weighted / total
    var = 0.0
    for i in range(nbins):
        d = centres[i] - mean
        var += counts[i] * d * d
    var /= total
    if var <= 0.0:
        return [(s, None) for s in candidates]

    prefix_count = [0.0] * (nbins + 1)
    prefix_sum = [0.0] * (nbins + 1)
    for i in range(nbins):
        prefix_count[i + 1] = prefix_count[i] + counts[i]
        prefix_sum[i + 1] = prefix_sum[i] + counts[i] * centres[i]

    out = []
    for s in candidates:
        c0 = prefix_count[s + 1]
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            out.append((s, None))
            continue
        m0 = prefix_sum[s + 1] / c0
        m1 = (weighted - prefix_sum[s + 1]) / c1
        eta = (c0 / total) * (c1 / total) * (m0 - m1) * (m0 - m1) / var
        out.append((s, eta))
    return out


def bmax_otsu(payload):
    """Pure Bmax tile selection + pooled Otsu split.

    ``payload`` keys: ``bin_edges`` (B+1 increasing edges), ``tiles`` (row-major
    list of {counts, valid_pixels, tile_pixels}), ``bmax_cutoff`` and
    ``threshold_range`` ([lo, hi], inclusive).

    Returns a dict with exactly ``status``, ``tile_bmax``, ``selected_tiles``,
    ``split_index``, ``threshold`` and ``criterion``.
    """
    edges = _payload_edges(payload)
    nbins = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(nbins)]
    lo, hi = _payload_range(payload)
    cutoff = _payload_cutoff(payload)

    tiles = payload.get('tiles')
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError('tiles must be a non-empty sequence')

    candidates = [s for s in range(nbins - 1) if lo <= edges[s + 1] <= hi]

    tile_counts = []
    tile_bmax = []
    for tile in tiles:
        counts = _tile_counts(tile, nbins)
        tile_counts.append(counts)
        valid = _tile_valid_pixels(tile, payload)
        total_px = _tile_total_pixels(tile, payload)
        eligible = (2 * valid) >= total_px
        if not eligible:
            tile_bmax.append(None)
            continue
        curve = _eta_curve(counts, centres, candidates)
        values = [e for _, e in curve if e is not None]
        tile_bmax.append(float(max(values)) if values else None)

    selected = []
    for idx, bmax in enumerate(tile_bmax):
        if bmax is not None and bmax > cutoff:
            selected.append(idx)

    result = {
        'status': 'NO_BIMODAL_TILE',
        'tile_bmax': tile_bmax,
        'selected_tiles': [],
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }
    if not selected:
        return result

    pooled = [0.0] * nbins
    for idx in selected:
        counts = tile_counts[idx]
        for b in range(nbins):
            pooled[b] += counts[b]

    curve = _eta_curve(pooled, centres, candidates)
    defined = [(s, e) for s, e in curve if e is not None]
    if not defined:
        return result

    eta_max = max(e for _, e in defined)
    chosen = None
    for s, e in defined:
        if e >= eta_max - 1e-12:
            chosen = (s, e)
            break
    if chosen is None:  # pragma: no cover - defensive
        chosen = defined[0]

    split_index, criterion = chosen
    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(i) for i in selected],
        'split_index': int(split_index),
        'threshold': float(edges[split_index + 1]),
        'criterion': float(criterion),
    }


# --------------------------------------------------------------------------- #
# Earth Engine side
# --------------------------------------------------------------------------- #

def _tile_geometry(cfg, row0, col0, size):
    """Axis-aligned tile rectangle on the frozen affine window grid."""
    a, b, c, d, e, f = [_to_float(v, 'window_transform') for v in cfg['window_transform']]
    xs = []
    ys = []
    for row in (row0, row0 + size):
        for col in (col0, col0 + size):
            xs.append(c + a * col + b * row)
            ys.append(f + d * col + e * row)
    return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def _reduce_kwargs(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg['max_pixels']),
        'tileScale': int(cfg['tile_scale']),
        'bestEffort': False,
    }


def _pick_histogram(raw):
    if not isinstance(raw, dict):
        return None
    value = raw.get('VV')
    if isinstance(value, (list, tuple)):
        return value
    for key, val in raw.items():
        if isinstance(val, (list, tuple)):
            return val
    return None


def _pick_number(raw):
    if not isinstance(raw, dict):
        return None
    value = raw.get('VV')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    for key, val in raw.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return val
    return None


def _histogram_counts(image, geometry, cfg, hmin, hmax, nbins):
    """256 per-bin counts from the mandated fixedHistogram reducer."""
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    raw = image.reduceRegion(reducer=reducer, **_reduce_kwargs(cfg, geometry)).getInfo()
    counts = [0] * nbins
    pairs = _pick_histogram(raw)
    if pairs is None:
        return counts
    if len(pairs) == 0:
        return counts
    step = (hmax - hmin) / float(nbins)
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('malformed histogram entry: %r' % (pair,))
        left = _to_float(pair[0], 'histogram bin edge')
        count = _to_float(pair[1], 'histogram bin count')
        if count < 0:
            raise ValueError('negative histogram count')
        idx = int(round((left - hmin) / step))
        if idx < 0 or idx >= nbins:
            raise ValueError('histogram bin edge outside range: %r' % (pair[0],))
        counts[idx] += _count_out(count)
    return [_count_out(v) for v in counts]


def _valid_pixel_count(image, geometry, cfg):
    """Unweighted count of unmasked (valid) pixels of the band inside the tile."""
    reducer = ee.Reducer.count().unweighted()
    raw = image.reduceRegion(reducer=reducer, **_reduce_kwargs(cfg, geometry)).getInfo()
    value = _pick_number(raw)
    if value is None:
        return 0
    return int(round(_to_float(value, 'valid_pixels')))


def _masked_placeholder():
    """Single-band image entirely masked (no classified pixels)."""
    return ee.Image.constant(0).updateMask(ee.Image(0))


def _main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    waterclass = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']

    hist_cfg = cfg['histogram']
    hmin = _to_float(hist_cfg['min'], 'histogram min')
    hmax = _to_float(hist_cfg['max'], 'histogram max')
    nbins = int(hist_cfg['bins'])
    edges = [hmin + i * (hmax - hmin) / float(nbins) for i in range(nbins + 1)]

    tile_size = int(cfg.get('tile_size', DEFAULT_TILE_SIZE))
    tile_pixels = tile_size * tile_size
    width = int(cfg['width'])
    height = int(cfg['height'])
    ncols = width // tile_size
    nrows = height // tile_size

    lo, hi = cfg['threshold_range']
    payload_base = {
        'bin_edges': edges,
        'bmax_cutoff': _to_float(cfg['bmax_cutoff'], 'bmax_cutoff'),
        'threshold_range': [_to_float(lo, 'lo'), _to_float(hi, 'hi')],
    }

    dates = {}
    waters = {}
    for date in ('pre', 'post'):
        image = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        tiles = []
        for i in range(nrows):
            for j in range(ncols):
                geometry = _tile_geometry(cfg, tile_size * i, tile_size * j, tile_size)
                counts = _histogram_counts(image, geometry, cfg, hmin, hmax, nbins)
                valid = _valid_pixel_count(image, geometry, cfg)
                tiles.append({
                    'counts': counts,
                    'valid_pixels': valid,
                    'tile_pixels': tile_pixels,
                })

        payload = dict(payload_base)
        payload['tiles'] = tiles
        result = bmax_otsu(payload)

        ok = result['status'] == 'OK'
        threshold = result['threshold']

        pooled = [0] * nbins
        for idx in result['selected_tiles']:
            tile_counts = tiles[int(idx)]['counts']
            for b in range(nbins):
                pooled[b] += tile_counts[b]

        if ok:
            water = image.lt(float(threshold))
        else:
            water = _masked_placeholder()
        waters[date] = water

        dates[date] = {
            'status': 'OK' if ok else 'NO_BIMODAL_TILE',
            'tile_valid_pixels': [int(t['valid_pixels']) for t in tiles],
            'tile_bmax': [None if b is None else float(b) for b in result['tile_bmax']],
            'selected_tiles': [int(x) for x in result['selected_tiles']],
            'split_index': (None if result['split_index'] is None
                            else int(result['split_index'])),
            'threshold': (None if result['threshold'] is None
                          else float(result['threshold'])),
            'criterion': (None if result['criterion'] is None
                          else float(result['criterion'])),
            'pooled_histogram_counts': [_count_out(v) for v in pooled],
        }
        print('DATE', date, dates[date]['status'], dates[date]['selected_tiles'])

    both_ok = dates['pre']['status'] == 'OK' and dates['post']['status'] == 'OK'

    if both_ok:
        known_class = (waterclass.eq(1).Or(waterclass.eq(2))
                       .Or(waterclass.eq(3)).unmask(0))
        masked_class = waterclass.mask().Not()
        has_obs = valid_obs.gt(0).unmask(0)
        known = known_class.Or(masked_class.And(has_obs)).unmask(0)
        permanent = waterclass.eq(3).unmask(0)

        pre_water = waters['pre']
        post_water = waters['post']
        base_mask = (post_water.mask().And(pre_water.mask())
                     .And(known).unmask(0))
        flood_values = (post_water.unmask(0)
                        .And(pre_water.unmask(0).Not())
                        .And(permanent.Not()))
        flood = flood_values.updateMask(base_mask)
    else:
        flood = _masked_placeholder()

    output_images = {
        'pre_water': waters['pre'],
        'post_water': waters['post'],
        'flood': flood,
    }

    outputs = {}
    for name in ('pre_water', 'post_water', 'flood'):
        outputs[name] = rio.save_raster(output_images[name], name)

    complete = both_ok
    for name in ('pre_water', 'post_water', 'flood'):
        receipt = outputs.get(name)
        if not isinstance(receipt, dict):
            complete = False
            continue
        if str(receipt.get('status', '')).strip().lower() != 'completed':
            complete = False

    status = 'OK' if complete else 'NO_BIMODAL_TILE'
    result = {
        'status': status,
        'pre': dates['pre'],
        'post': dates['post'],
        'outputs': outputs,
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print('TASK_DONE', cfg.get('task_id'), status)


if __name__ == '__main__':
    _main()
