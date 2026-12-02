"""Tile-based Bmax-Otsu pre/post flood workflow (task L2)."""

import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


# --------------------------------------------------------------------------
# Required pure function (no Earth Engine calls, no file/network I/O)
# --------------------------------------------------------------------------
def bmax_otsu(payload):
    """Per-tile Bmax selection plus pooled Otsu split on the selected tiles."""
    if not isinstance(payload, dict):
        raise ValueError('payload must be a mapping')

    edges = [float(v) for v in payload['bin_edges']]
    if len(edges) < 2:
        raise ValueError('need B+1 bin edges with B >= 1')
    for value in edges:
        if not math.isfinite(value):
            raise ValueError('bin edges must be finite')
    for k in range(len(edges) - 1):
        if not edges[k] < edges[k + 1]:
            raise ValueError('bin edges must be strictly increasing')
    nbins = len(edges) - 1
    centers = [(edges[k] + edges[k + 1]) / 2.0 for k in range(nbins)]

    cutoff = float(payload['bmax_cutoff'])
    if not (math.isfinite(cutoff) and 0.0 < cutoff < 1.0):
        raise ValueError('bmax_cutoff must satisfy 0 < cutoff < 1')

    rng = payload['threshold_range']
    if len(rng) != 2:
        raise ValueError('threshold_range must contain two values')
    lo = float(rng[0])
    hi = float(rng[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError('threshold_range must be finite with lo <= hi')

    tiles = list(payload['tiles'])
    if not tiles:
        raise ValueError('tiles must be a non-empty list')

    candidates = [s for s in range(nbins - 1) if lo <= edges[s + 1] <= hi]

    def aggregate(counts):
        if len(counts) != nbins:
            raise ValueError('each tile needs exactly B counts')
        pc = [0.0] * (nbins + 1)
        px = [0.0] * (nbins + 1)
        px2 = [0.0] * (nbins + 1)
        npos = 0
        for k in range(nbins):
            value = float(counts[k])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError('counts must be finite and nonnegative')
            if value > 0.0:
                npos += 1
            pc[k + 1] = pc[k] + value
            weighted = value * centers[k]
            px[k + 1] = px[k] + weighted
            px2[k + 1] = px2[k] + weighted * centers[k]
        return pc, px, px2, pc[nbins], npos

    def eta_list(agg):
        pc, px, px2, total, npos = agg
        if total <= 0.0 or npos < 2:
            return []
        mean = px[nbins] / total
        var = px2[nbins] / total - mean * mean
        if not var > 0.0:
            return []
        out = []
        for s in candidates:
            c0 = pc[s + 1]
            c1 = total - c0
            if not c0 > 0.0 or not c1 > 0.0:
                continue
            m0 = px[s + 1] / c0
            m1 = (px[nbins] - px[s + 1]) / c1
            delta = m0 - m1
            out.append((s, (c0 / total) * (c1 / total) * delta * delta / var))
        return out

    tile_bmax = []
    tile_counts = []
    for tile in tiles:
        counts = tile['counts']
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']
        if isinstance(valid_pixels, bool) or isinstance(tile_pixels, bool):
            raise ValueError('valid_pixels and tile_pixels must be integers')
        valid_pixels = int(valid_pixels)
        tile_pixels = int(tile_pixels)
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError('need tile_pixels > 0 and 0 <= valid_pixels <= tile_pixels')
        agg = aggregate(counts)
        tile_counts.append(counts)
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        best = None
        for _split, value in eta_list(agg):
            if best is None or value > best:
                best = value
        tile_bmax.append(best)

    selected = [k for k, value in enumerate(tile_bmax)
                if value is not None and value > cutoff]

    no_result = {'status': 'NO_BIMODAL_TILE',
                 'tile_bmax': tile_bmax,
                 'selected_tiles': [],
                 'split_index': None,
                 'threshold': None,
                 'criterion': None}
    if not selected:
        return no_result

    pooled = [0.0] * nbins
    for k in selected:
        src = tile_counts[k]
        for b in range(nbins):
            pooled[b] += float(src[b])

    etas = eta_list(aggregate(pooled))
    if not etas:
        return no_result

    best = None
    for _split, value in etas:
        if best is None or value > best:
            best = value
    target = best - 1e-12
    chosen_split = None
    chosen_value = None
    for split, value in etas:  # ascending split index -> first hit is smallest s
        if value >= target:
            chosen_split = split
            chosen_value = value
            break
    if chosen_split is None:
        return no_result

    return {'status': 'OK',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected,
            'split_index': int(chosen_split),
            'threshold': float(edges[chosen_split + 1]),
            'criterion': float(chosen_value)}


# --------------------------------------------------------------------------
# Earth Engine helpers
# --------------------------------------------------------------------------
def build_edges(hmin, hmax, nbins):
    step = (float(hmax) - float(hmin)) / float(nbins)
    return [float(hmin) + k * step for k in range(nbins + 1)]


def block_geometry(transform, crs, row, col, size):
    """Axis-aligned rectangle of a size x size block of the frozen grid."""
    a, b, c, d, e, f = [float(v) for v in transform]
    cols0 = col * size
    rows0 = row * size
    cols1 = cols0 + size
    rows1 = rows0 + size
    x0 = a * cols0 + b * rows0 + c
    y0 = d * cols0 + e * rows0 + f
    x1 = a * cols1 + b * rows1 + c
    y1 = d * cols1 + e * rows1 + f
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
    return ee.Geometry.Rectangle([xmin, ymin, xmax, ymax],
                                 proj=ee.Projection(crs), geodesic=False)


def reduce_block(image, cfg, geometry, hmin, hmax, nbins, step):
    """Fixed histogram counts and unweighted VV valid-pixel count for one block."""
    valid = image.multiply(0).add(1).rename('valid')
    paired = image.rename('VV').addBands(valid)
    reducer = (ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
               .combine(ee.Reducer.count().unweighted(), '', False))
    info = paired.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=cfg['crs'],
        crsTransform=[float(v) for v in cfg['window_transform']],
        maxPixels=int(cfg.get('max_pixels', 100000000)),
        tileScale=float(cfg.get('tile_scale', 4)),
        bestEffort=False,
    ).getInfo() or {}

    counts = [0.0] * nbins
    raw = info.get('histogram')
    if raw:
        for entry in raw:
            if len(entry) != 2:
                raise ValueError('malformed histogram entry')
            start = float(entry[0])
            count = float(entry[1])
            if not math.isfinite(start) or not math.isfinite(count):
                raise ValueError('malformed histogram entry')
            index = int(round((start - hmin) / step))
            if index < 0 or index >= nbins:
                raise ValueError('histogram bin outside the fixed bin layout')
            counts[index] += count

    raw_valid = info.get('count')
    valid_pixels = int(round(float(raw_valid))) if raw_valid is not None else 0
    return counts, valid_pixels


def masked_zero(image):
    """Fully masked single-band image (nothing classified)."""
    return image.multiply(0).updateMask(ee.Image(0))


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']

    hmin = float(cfg['histogram']['min'])
    hmax = float(cfg['histogram']['max'])
    nbins = int(cfg['histogram']['bins'])
    step = (hmax - hmin) / float(nbins)
    edges = build_edges(hmin, hmax, nbins)

    tile_size = int(cfg.get('tile_size', 512))
    width = int(cfg['width'])
    height = int(cfg['height'])
    n_rows = height // tile_size
    n_cols = width // tile_size
    tile_pixels = tile_size * tile_size

    cutoff = float(cfg['bmax_cutoff'])
    lo = float(cfg['threshold_range'][0])
    hi = float(cfg['threshold_range'][1])
    transform = [float(v) for v in cfg['window_transform']]
    crs = cfg['crs']

    images = {}
    for date in ('pre', 'post'):
        images[date] = (ee.Image(cfg[date + '_id']).select('VV').toDouble()
                        .updateMask(county))

    date_entries = {}
    date_results = {}
    for date in ('pre', 'post'):
        counts_list = []
        valid_list = []
        for row in range(n_rows):
            for col in range(n_cols):
                geometry = block_geometry(transform, crs, row, col, tile_size)
                counts, valid_pixels = reduce_block(
                    images[date], cfg, geometry, hmin, hmax, nbins, step)
                counts_list.append(counts)
                valid_list.append(valid_pixels)

        payload = {'bin_edges': edges,
                   'bmax_cutoff': cutoff,
                   'threshold_range': [lo, hi],
                   'tiles': [{'counts': counts_list[k],
                              'valid_pixels': valid_list[k],
                              'tile_pixels': tile_pixels}
                             for k in range(len(counts_list))]}
        res = bmax_otsu(payload)
        date_results[date] = res

        pooled = [0] * nbins
        for k in res['selected_tiles']:
            src = counts_list[k]
            for b in range(nbins):
                pooled[b] += int(round(float(src[b])))

        date_entries[date] = {
            'status': res['status'],
            'tile_valid_pixels': [int(v) for v in valid_list],
            'tile_bmax': res['tile_bmax'],
            'selected_tiles': res['selected_tiles'],
            'split_index': res['split_index'],
            'threshold': res['threshold'],
            'criterion': res['criterion'],
            'pooled_histogram_counts': pooled,
        }

    # Water classification per date (mask = county AND that date's VV observation).
    water = {}
    for date in ('pre', 'post'):
        res = date_results[date]
        if res['status'] == 'OK' and res['threshold'] is not None:
            water[date] = images[date].lt(float(res['threshold']))
        else:
            water[date] = masked_zero(images[date])

    # JRC masks: known = waterClass in {1,2,3} OR (masked waterClass AND valid_obs > 0)
    water_class = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']
    class_known = (water_class.eq(1).Or(water_class.eq(2)).Or(water_class.eq(3))
                   .unmask(0))
    class_missing = water_class.mask().Not()
    obs_positive = valid_obs.gt(0).unmask(0)
    known = class_known.Or(class_missing.And(obs_positive)).unmask(0)
    permanent = water_class.eq(3).unmask(0)

    if (date_results['pre']['status'] == 'OK'
            and date_results['post']['status'] == 'OK'):
        flood = (water['post']
                 .And(water['pre'].Not())
                 .And(permanent.Not())
                 .updateMask(known))
    else:
        flood = masked_zero(images['post'])

    receipts = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
                'post_water': rio.save_raster(water['post'], 'post_water'),
                'flood': rio.save_raster(flood, 'flood')}

    dates_ok = all(date_results[d]['status'] == 'OK' for d in ('pre', 'post'))
    exports_ok = all(isinstance(r, dict) and r.get('status') == 'completed'
                     for r in receipts.values())
    status = 'OK' if (dates_ok and exports_ok) else 'NO_BIMODAL_TILE'

    result = {'status': status,
              'pre': date_entries['pre'],
              'post': date_entries['post'],
              'outputs': receipts}
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False),
        encoding='utf-8')
    print('DONE', cfg.get('task_id'), status)


if __name__ == '__main__':
    main()
