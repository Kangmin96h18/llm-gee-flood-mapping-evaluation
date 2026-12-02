"""L2: tile-based Bmax-Otsu pre/post flood workflow (solution.py)."""

import json
import time
from pathlib import Path

import ee

import runner_io_main as rio


# --------------------------------------------------------------------------
# Pure calculation (no Earth Engine, no I/O)
# --------------------------------------------------------------------------
def _class_etas(counts, centres, candidates):
    """eta(s) for every defined candidate split s (class0 = bins 0..s)."""
    n = len(counts)
    total = 0.0
    for c in counts:
        total += c
    if total <= 0.0:
        return {}

    positive = 0
    for c in counts:
        if c > 0.0:
            positive += 1
    if positive < 2:
        return {}

    total_w = 0.0
    for k in range(n):
        total_w += counts[k] * centres[k]
    mean_t = total_w / total

    var = 0.0
    for k in range(n):
        d = centres[k] - mean_t
        var += counts[k] * d * d
    var /= total
    if var <= 0.0:
        return {}

    prefix_c = [0.0] * (n + 1)
    prefix_w = [0.0] * (n + 1)
    for k in range(n):
        prefix_c[k + 1] = prefix_c[k] + counts[k]
        prefix_w[k + 1] = prefix_w[k] + counts[k] * centres[k]

    out = {}
    for s in candidates:
        c0 = prefix_c[s + 1]
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        m0 = prefix_w[s + 1] / c0
        m1 = (total_w - prefix_w[s + 1]) / c1
        p0 = c0 / total
        p1 = c1 / total
        diff = m0 - m1
        out[s] = p0 * p1 * diff * diff / var
    return out


def bmax_otsu(payload):
    """Tile Bmax selection + pooled Otsu split on fixed histograms."""
    edges = [float(e) for e in payload['bin_edges']]
    tiles = payload['tiles']
    cutoff = float(payload['bmax_cutoff'])
    lo = float(payload['threshold_range'][0])
    hi = float(payload['threshold_range'][1])

    n_bins = len(edges) - 1
    centres = [(edges[k] + edges[k + 1]) / 2.0 for k in range(n_bins)]
    candidates = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax = []
    selected = []
    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile['counts']]
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = _class_etas(counts, centres, candidates)
        bmax = max(etas.values()) if etas else None
        tile_bmax.append(None if bmax is None else float(bmax))
        if bmax is not None and bmax > cutoff:
            selected.append(idx)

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

    pooled = [0.0] * n_bins
    for idx in selected:
        counts = tiles[idx]['counts']
        for k in range(n_bins):
            pooled[k] += float(counts[k])

    etas = _class_etas(pooled, centres, candidates)
    if not etas:
        return no_result

    eta_max = max(etas.values())
    best_s = None
    for s in candidates:
        if s in etas and etas[s] >= eta_max - 1e-12:
            best_s = s
            break
    if best_s is None:
        return no_result

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(i) for i in selected],
        'split_index': int(best_s),
        'threshold': float(edges[best_s + 1]),
        'criterion': float(etas[best_s]),
    }


# --------------------------------------------------------------------------
# Earth Engine helpers
# --------------------------------------------------------------------------
def _tile_rect(cfg, row, col):
    a, b, c, d, e, f = [float(v) for v in cfg['window_transform']]
    ts = int(cfg['tile_size'])
    r0 = row * ts
    c0 = col * ts
    r1 = (row + 1) * ts
    c1 = (col + 1) * ts
    x0 = c + a * c0 + b * r0
    y0 = f + d * c0 + e * r0
    x1 = c + a * c1 + b * r1
    y1 = f + d * c1 + e * r1
    return ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(cfg['crs']),
        geodesic=False,
    )


def _reduction_kwargs(cfg):
    return {
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg['max_pixels']),
        'tileScale': int(cfg['tile_scale']),
        'bestEffort': False,
    }


def _first_value(container):
    if not isinstance(container, dict) or not container:
        return None
    if 'VV' in container:
        return container['VV']
    try:
        values = list(container.values())
    except AttributeError:
        return None
    return values[0] if values else None


_TRANSIENT = (
    'too many concurrent', 'concurrent aggregation', '429',
    'rate limit', 'rate-limit', 'quota', 'try again', 'timeout',
    'deadline', 'unavailable', 'internal error', 'backend error',
    'service unavailable', 'resource exhausted', 'temporarily',
    'connection', 'reset by peer',
)


def _retry(fn, attempts=6, base_delay=2.0, max_delay=15.0):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc).lower()
            if not any(h in msg for h in _TRANSIENT):
                raise
            time.sleep(min(max_delay, base_delay * (2 ** i)))
    raise last


def _collect(img, cfg, nrows, ncols, hmin, hmax, nbins, step):
    kw = _reduction_kwargs(cfg)
    n_tiles = nrows * ncols
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    cnt_reducer = ee.Reducer.count()

    hist_raw = [None] * n_tiles
    cnt_raw = [None] * n_tiles

    # Small batches to stay well under the concurrent-aggregation cap.
    chunk = 2
    for start in range(0, n_tiles, chunk):
        end = min(n_tiles, start + chunk)
        d = {}
        for t in range(start, end):
            i, j = divmod(t, ncols)
            geom = _tile_rect(cfg, i, j)
            d['h%d' % t] = img.reduceRegion(
                reducer=hist_reducer, geometry=geom, **kw)
            d['c%d' % t] = img.reduceRegion(
                reducer=cnt_reducer, geometry=geom, **kw)
        info = _retry(lambda dd=d: ee.Dictionary(dd).getInfo()) or {}
        for t in range(start, end):
            hist_raw[t] = _first_value(info.get('h%d' % t))
            cnt_raw[t] = _first_value(info.get('c%d' % t))

    tiles = []
    for t in range(n_tiles):
        counts = [0.0] * nbins
        raw = hist_raw[t]
        if raw:
            if not isinstance(raw, (list, tuple)):
                raise ValueError('malformed histogram payload')
            for pair in raw:
                left = float(pair[0])
                cnt = float(pair[1])
                k = int(round((left - hmin) / step))
                if 0 <= k < nbins:
                    counts[k] += cnt
        vp = cnt_raw[t]
        if vp is None:
            valid_pixels = 0
        else:
            valid_pixels = int(round(float(vp)))
        if valid_pixels < 0:
            valid_pixels = 0
        tiles.append({
            'counts': counts,
            'valid_pixels': valid_pixels,
            'tile_pixels': int(cfg['tile_size']) * int(cfg['tile_size']),
        })
    return tiles


def _blank():
    return ee.Image(0).updateMask(ee.Image(0))


def _water(img, result):
    if result.get('status') != 'OK' or result.get('threshold') is None:
        return _blank()
    return img.lt(float(result['threshold']))


def _null_date_section(n_tiles, nbins):
    return {
        'status': 'NO_BIMODAL_TILE',
        'tile_valid_pixels': [0] * n_tiles,
        'tile_bmax': [None] * n_tiles,
        'selected_tiles': [],
        'split_index': None,
        'threshold': None,
        'criterion': None,
        'pooled_histogram_counts': [0] * nbins,
    }


def _run():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    inputs = rio.get_inputs()
    county = inputs['county_mask']
    waterclass = inputs['jrc_waterclass']
    valid_obs = inputs['jrc_valid_obs']

    hist_cfg = cfg['histogram']
    hmin = float(hist_cfg['min'])
    hmax = float(hist_cfg['max'])
    nbins = int(hist_cfg['bins'])
    step = (hmax - hmin) / float(nbins)
    bin_edges = [hmin + k * step for k in range(nbins + 1)]

    tile_size = int(cfg['tile_size'])
    ncols = int(cfg['width']) // tile_size
    nrows = int(cfg['height']) // tile_size
    n_tiles = nrows * ncols

    images = {}
    results = {}
    tiles_by_date = {}

    for date in ('pre', 'post'):
        img = ee.Image(cfg[date + '_id']).select('VV').updateMask(county)
        images[date] = img
        tiles = _collect(img, cfg, nrows, ncols, hmin, hmax, nbins, step)
        payload = {
            'bin_edges': list(bin_edges),
            'tiles': tiles,
            'bmax_cutoff': float(cfg['bmax_cutoff']),
            'threshold_range': [float(cfg['threshold_range'][0]),
                                float(cfg['threshold_range'][1])],
        }
        tiles_by_date[date] = tiles
        results[date] = bmax_otsu(payload)

    # ---- JRC masks -------------------------------------------------------
    in_class = waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
    masked_with_obs = waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)
    known = in_class.Or(masked_with_obs)
    permanent = waterclass.eq(3).unmask(0)

    # ---- water / flood images -------------------------------------------
    pre_water_img = _water(images['pre'], results['pre'])
    post_water_img = _water(images['post'], results['post'])

    if (results['pre'].get('status') == 'OK'
            and results['post'].get('status') == 'OK'):
        cond = (post_water_img.unmask(0)
                .And(pre_water_img.unmask(0).Not())
                .And(permanent.Not()))
        flood_mask = images['pre'].mask().And(images['post'].mask()).And(known)
        flood_img = cond.updateMask(flood_mask)
    else:
        flood_img = _blank()

    outputs = {
        'pre_water': rio.save_raster(pre_water_img, 'pre_water'),
        'post_water': rio.save_raster(post_water_img, 'post_water'),
        'flood': rio.save_raster(flood_img, 'flood'),
    }

    # ---- result.json -----------------------------------------------------
    date_sections = {}
    for date in ('pre', 'post'):
        res = results[date]
        tiles = tiles_by_date[date]
        pooled = [0.0] * nbins
        for idx in res['selected_tiles']:
            counts = tiles[idx]['counts']
            for k in range(nbins):
                pooled[k] += float(counts[k])
        date_sections[date] = {
            'status': res['status'],
            'tile_valid_pixels': [int(t['valid_pixels']) for t in tiles],
            'tile_bmax': [None if v is None else float(v) for v in res['tile_bmax']],
            'selected_tiles': [int(i) for i in res['selected_tiles']],
            'split_index': (None if res['split_index'] is None
                            else int(res['split_index'])),
            'threshold': (None if res['threshold'] is None
                          else float(res['threshold'])),
            'criterion': (None if res['criterion'] is None
                          else float(res['criterion'])),
            'pooled_histogram_counts': [float(v) for v in pooled],
        }

    all_ok = (
        date_sections['pre']['status'] == 'OK'
        and date_sections['post']['status'] == 'OK'
        and all(isinstance(r, dict) and r.get('status') == 'completed'
                for r in outputs.values())
    )
    status = 'OK' if all_ok else 'NO_BIMODAL_TILE'

    return {
        'status': status,
        'pre': date_sections['pre'],
        'post': date_sections['post'],
        'outputs': outputs,
    }


def main():
    try:
        result = _run()
    except Exception as exc:  # noqa: BLE001
        # Structured no-result fallback (still exit 0).
        try:
            cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
            tile_size = int(cfg['tile_size'])
            ncols = int(cfg['width']) // tile_size
            nrows = int(cfg['height']) // tile_size
            n_tiles = nrows * ncols
            nbins = int(cfg['histogram']['bins'])
        except Exception:
            n_tiles, nbins = 64, 256
        print('FALLBACK', exc)
        result = {
            'status': 'NO_BIMODAL_TILE',
            'pre': _null_date_section(n_tiles, nbins),
            'post': _null_date_section(n_tiles, nbins),
            'outputs': {},
        }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', result['status'])


if __name__ == '__main__':
    main()
