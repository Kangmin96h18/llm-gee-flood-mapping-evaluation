"""L2: tile-based Bmax-Otsu pre/post flood workflow.

Module top level defines the pure function ``bmax_otsu`` (no GEE, no I/O).
The main flow (behind ``if __name__ == "__main__"``) reads task.json, uses
runner_io_main.get_inputs(), performs the frozen-grid tile reductions on the
two Sentinel-1 scenes, calls bmax_otsu once per date with the actual GEE
reduction results, builds water/flood masks from the returned values,
exports the three allowed rasters via runner_io_main.save_raster and writes
result.json.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee


# ---------------------------------------------------------------------------
# Pure function (contract: bmax_otsu). No GEE calls, no file/network I/O.
# ---------------------------------------------------------------------------

def _candidate_splits(edges, lo, hi):
    """Splits s = 0..B-2 whose threshold edge_(s+1) lies in [lo, hi]."""
    b = len(edges) - 1
    return [s for s in range(b - 1) if lo <= edges[s + 1] <= hi]


def _etas_for_histogram(counts, centers, candidates):
    """Return {s: eta(s)} for the defined candidate splits of one histogram.

    The whole histogram is undefined if its total count is 0 or fewer than
    two bins have a positive count (sigma_T^2 is then exactly zero). A
    candidate split is undefined if either class total count is 0.
    """
    b = len(counts)
    total = 0.0
    positive = 0
    for c in counts:
        total += c
        if c > 0.0:
            positive += 1
    if not (total > 0.0) or positive < 2:
        return {}
    mean = 0.0
    for c, x in zip(counts, centers):
        mean += c * x
    mean /= total
    var = 0.0
    for c, x in zip(counts, centers):
        d = x - mean
        var += c * d * d
    var /= total
    if not (var > 0.0) or not math.isfinite(var):
        return {}
    pre_c = [0.0] * (b + 1)
    pre_x = [0.0] * (b + 1)
    for i in range(b):
        pre_c[i + 1] = pre_c[i] + counts[i]
        pre_x[i + 1] = pre_x[i] + counts[i] * centers[i]
    total_x = pre_x[b]
    etas = {}
    for s in candidates:
        s0 = pre_c[s + 1]
        s1 = total - s0
        if not (s0 > 0.0) or not (s1 > 0.0):
            continue
        m0 = pre_x[s + 1] / s0
        m1 = (total_x - pre_x[s + 1]) / s1
        diff = m0 - m1
        eta = (s0 / total) * (s1 / total) * diff * diff / var
        if math.isfinite(eta):
            etas[s] = eta
    return etas


def bmax_otsu(payload):
    """Pure Bmax-Otsu contract function.

    payload keys:
      bin_edges      : B+1 strictly increasing finite edges (B >= 1)
      tiles          : non-empty list, row-major; each tile is a dict with
                       counts (B nonnegative finite fractional counts),
                       valid_pixels (0 <= vp <= tile_pixels) and
                       tile_pixels (> 0)
      bmax_cutoff    : 0 < cutoff < 1
      threshold_range: inclusive [lo, hi] with lo <= hi
    """
    edges = [float(e) for e in payload['bin_edges']]
    b = len(edges) - 1
    cutoff = float(payload['bmax_cutoff'])
    lo = float(payload['threshold_range'][0])
    hi = float(payload['threshold_range'][1])
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(b)]
    candidates = _candidate_splits(edges, lo, hi)

    tile_bmax = []
    selected = []
    all_counts = []
    for idx, tile in enumerate(payload['tiles']):
        counts = [float(c) for c in tile['counts']]
        all_counts.append(counts)
        valid_pixels = float(tile['valid_pixels'])
        tile_pixels = float(tile['tile_pixels'])
        if tile_pixels <= 0.0 or not (2.0 * valid_pixels >= tile_pixels):
            tile_bmax.append(None)
            continue
        etas = _etas_for_histogram(counts, centers, candidates)
        if not etas:
            tile_bmax.append(None)
            continue
        bmax = max(etas[k] for k in etas)
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(int(idx))

    def _no_result():
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    if not selected:
        return _no_result()

    pooled = [0.0] * b
    for idx in selected:
        cs = all_counts[idx]
        for k in range(b):
            pooled[k] += cs[k]
    etas = _etas_for_histogram(pooled, centers, candidates)
    if not etas:
        return _no_result()
    eta_max = max(etas[k] for k in etas)
    best = None
    for s in sorted(etas.keys()):
        if etas[s] >= eta_max - 1e-12:
            best = s
            break
    if best is None:
        return _no_result()
    return {
        'status': 'OK',
        'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
        'selected_tiles': selected,
        'split_index': int(best),
        'threshold': float(edges[best + 1]),
        'criterion': float(etas[best]),
    }


# ---------------------------------------------------------------------------
# GEE-side helpers (used only from main()).
# ---------------------------------------------------------------------------

def _json_num(x):
    """Plain Python int for integral values, else plain float."""
    f = float(x)
    if f.is_integer():
        return int(f)
    return f


def _rect_from_pixels(cfg, col0, row0, w_px, h_px):
    tr = cfg['window_transform']
    a, bb, c, d, e, f = (float(tr[0]), float(tr[1]), float(tr[2]),
                         float(tr[3]), float(tr[4]), float(tr[5]))
    xs = []
    ys = []
    for cc, rr in ((col0, row0), (col0 + w_px, row0),
                   (col0, row0 + h_px), (col0 + w_px, row0 + h_px)):
        xs.append(a * cc + bb * rr + c)
        ys.append(d * cc + e * rr + f)
    return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)


def _reduction_args(cfg, geometry):
    return {
        'geometry': geometry,
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': cfg['max_pixels'],
        'tileScale': cfg['tile_scale'],
        'bestEffort': False,
    }


def _parse_histogram(raw, hmin, hmax, nbins):
    """256 counts from fixedHistogram transport; missing/null/empty -> zeros.

    A malformed non-empty histogram is an error.
    """
    counts = [0.0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError('malformed histogram payload')
    width = hmax - hmin
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('malformed histogram entry: %r' % (item,))
        left, cnt = item[0], item[1]
        if isinstance(left, bool) or isinstance(cnt, bool):
            raise ValueError('malformed histogram entry: %r' % (item,))
        if left is None or cnt is None:
            raise ValueError('malformed histogram entry: %r' % (item,))
        left = float(left)
        cnt = float(cnt)
        if not math.isfinite(left) or not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError('malformed histogram entry: %r' % (item,))
        if left < hmin or left >= hmax:
            raise ValueError('histogram edge out of range: %r' % (left,))
        idx = int(round((left - hmin) * nbins / width))
        if idx < 0 or idx >= nbins:
            raise ValueError('histogram edge out of range: %r' % (left,))
        counts[idx] = cnt
    return counts


def _split_combined(res):
    """Split combined reduceRegion dict into (hist_raw, n_valid).

    Returns None when the payload is not the expected one-list + one-number
    shape, so the caller can fall back to separate reductions.
    """
    if not isinstance(res, dict) or not res:
        return None
    hist_raw = None
    nval = 0.0
    saw_number = False
    for k in res.keys():
        v = res[k]
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            if hist_raw is not None:
                return None
            hist_raw = list(v)
        elif isinstance(v, bool):
            return None
        elif isinstance(v, (int, float)):
            if saw_number:
                return None
            nval = float(v)
            saw_number = True
        else:
            return None
    return (hist_raw if hist_raw is not None else [], nval)


def _pick_list(res):
    if isinstance(res, dict):
        for k in res.keys():
            if isinstance(res[k], (list, tuple)):
                return list(res[k])
    return None


def _pick_number(res):
    if isinstance(res, dict):
        for k in res.keys():
            v = res[k]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return 0.0


def _collect_date_tiles(vv_county, rects, cfg, hmin, hmax, nbins, tile_pixels):
    """Per-tile fixedHistogram counts and unweighted valid pixel counts."""
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    vv_band = vv_county.rename('VV')
    ones = vv_county.multiply(0).add(1).rename('valid')
    combo_img = ee.Image.cat([vv_band, ones])
    combo_reducer = hist_reducer.combine(ee.Reducer.sum().unweighted(), '', False)

    def work(rect):
        args = _reduction_args(cfg, rect)
        parsed = None
        try:
            res = combo_img.reduceRegion(reducer=combo_reducer, **args).getInfo()
            parsed = _split_combined(res)
        except Exception:
            parsed = None
        if parsed is None:
            hres = vv_county.reduceRegion(reducer=hist_reducer, **args).getInfo()
            hist_raw = _pick_list(hres)
            cres = ones.reduceRegion(reducer=ee.Reducer.sum().unweighted(),
                                     **args).getInfo()
            nval = _pick_number(cres)
        else:
            hist_raw, nval = parsed
        counts = _parse_histogram(hist_raw, hmin, hmax, nbins)
        n_valid = int(round(nval))
        if n_valid < 0:
            n_valid = 0
        if n_valid > tile_pixels:
            n_valid = tile_pixels
        return counts, n_valid

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, rects))

    counts_list = [r[0] for r in results]
    valid_list = [r[1] for r in results]
    tiles = [{'counts': counts_list[k],
              'valid_pixels': valid_list[k],
              'tile_pixels': tile_pixels} for k in range(len(rects))]
    return tiles, counts_list, valid_list


def _fully_masked():
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    import runner_io_main as rio
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    hcfg = cfg['histogram']
    hmin = float(hcfg['min'])
    hmax = float(hcfg['max'])
    nbins = int(hcfg['bins'])
    edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]

    tile_size = int(cfg['tile_size'])
    width = int(cfg['width'])
    height = int(cfg['height'])
    ncols = width // tile_size
    nrows = height // tile_size
    tile_pixels = tile_size * tile_size

    # Row-major tiles: id = 8*i + j covers rows 512i..512i+511, cols 512j..512j+511.
    rects = []
    for i in range(nrows):
        for j in range(ncols):
            rects.append(_rect_from_pixels(cfg, j * tile_size, i * tile_size,
                                           tile_size, tile_size))

    # Sentinel-1 VV (already dB), observation masks preserved, county applied.
    vv = {}
    for date in ('pre', 'post'):
        img = ee.Image(cfg[date + '_id']).select('VV')
        vv[date] = img.updateMask(county)

    date_results = {}
    thresholds = {}
    for date in ('pre', 'post'):
        tiles, counts_list, valid_list = _collect_date_tiles(
            vv[date], rects, cfg, hmin, hmax, nbins, tile_pixels)
        payload = {
            'bin_edges': edges,
            'tiles': tiles,
            'bmax_cutoff': float(cfg['bmax_cutoff']),
            'threshold_range': [float(cfg['threshold_range'][0]),
                                float(cfg['threshold_range'][1])],
        }
        out = bmax_otsu(payload)

        pooled = [0.0] * nbins
        for idx in out['selected_tiles']:
            cs = counts_list[idx]
            for k in range(nbins):
                pooled[k] += cs[k]

        date_results[date] = {
            'status': out['status'],
            'tile_valid_pixels': [int(v) for v in valid_list],
            'tile_bmax': [None if v is None else float(v) for v in out['tile_bmax']],
            'selected_tiles': [int(i) for i in out['selected_tiles']],
            'split_index': None if out['split_index'] is None else int(out['split_index']),
            'threshold': None if out['threshold'] is None else float(out['threshold']),
            'criterion': None if out['criterion'] is None else float(out['criterion']),
            'pooled_histogram_counts': [_json_num(c) for c in pooled],
        }
        thresholds[date] = float(out['threshold']) if out['status'] == 'OK' else None
        print('date %s -> %s threshold=%s selected=%d' %
              (date, out['status'], thresholds[date], len(out['selected_tiles'])))

    # Water per date: strictly below threshold, defined on county/date-valid pixels.
    water = {}
    for date in ('pre', 'post'):
        t = thresholds[date]
        if t is None:
            water[date] = _fully_masked()
        else:
            water[date] = vv[date].lt(t)

    # JRC distinctions: known = waterClass in {1,2,3} OR (masked wc AND obs > 0);
    # permanent = waterClass == 3. Both built unmasked everywhere (0/1).
    in_123 = (wc.eq(1).unmask(0).Or(wc.eq(2).unmask(0)).Or(wc.eq(3).unmask(0)))
    obs_known = wc.mask().Not().And(obs.gt(0).unmask(0))
    known = in_123.Or(obs_known)
    permanent = wc.eq(3).unmask(0)

    if thresholds['pre'] is not None and thresholds['post'] is not None:
        flood = (water['post'].And(water['pre'].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = _fully_masked()

    outputs = {}
    for name, img in (('pre_water', water['pre']),
                      ('post_water', water['post']),
                      ('flood', flood)):
        outputs[name] = rio.save_raster(img, name)
        print('exported', name, outputs[name].get('status') if isinstance(outputs[name], dict) else outputs[name])

    all_completed = all(isinstance(outputs[n], dict) and outputs[n].get('status') == 'completed'
                        for n in ('pre_water', 'post_water', 'flood'))
    both_ok = (date_results['pre']['status'] == 'OK'
               and date_results['post']['status'] == 'OK')
    status = 'OK' if (both_ok and all_completed) else 'NO_BIMODAL_TILE'

    result = {
        'status': status,
        'pre': date_results['pre'],
        'post': date_results['post'],
        'outputs': outputs,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')
    print('DONE', status)


if __name__ == '__main__':
    main()
