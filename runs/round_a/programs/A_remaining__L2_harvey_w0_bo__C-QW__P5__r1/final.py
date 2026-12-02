"""L2 (task L2_harvey_w0_bo): tile-based Bmax-Otsu pre/post flood workflow.

Module import is side-effect free (no GEE initialization, no flow execution).
The pure function bmax_otsu() performs all threshold statistics; the main flow
feeds it actual GEE reduction results and uses its return value for the main
result.json and for the exported classification rasters.
"""

import json
import math
import time
from pathlib import Path

import ee

import runner_io_main as rio


# ---------------------------------------------------------------------------
# Pure function (no GEE calls, no file/network I/O)
# ---------------------------------------------------------------------------

def _bin_centers(edges):
    """Bin centres x_i = (edge_i + edge_{i+1}) / 2."""
    return [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(edges) - 1)]


def _candidate_etas(counts, centers, edges, lo, hi):
    """Return {split s: eta(s)} for defined candidate splits, or None.

    Candidate splits are s = 0 .. B-2 with lo <= edges[s+1] <= hi (inclusive).
    Class 0 = bins 0..s, class 1 = bins s+1..B-1.
    eta(s) = P0 * P1 * (m0 - m1)^2 / sigmaT^2 (population variance, all bins).
    A candidate is undefined if either class total count is 0.  The whole
    histogram is undefined if total count is 0 or fewer than two bins have a
    positive count (applied directly, not via a float variance test).
    """
    n_bins = len(counts)
    total = 0.0
    total_wx = 0.0
    positive = 0
    for c, x in zip(counts, centers):
        total += c
        total_wx += c * x
        if c > 0.0:
            positive += 1
    if not (total > 0.0) or positive < 2:
        return None
    mean = total_wx / total
    var = 0.0
    for c, x in zip(counts, centers):
        d = x - mean
        var += c * d * d
    var /= total
    if not (var > 0.0):
        # Defensive only: with >= 2 positive bins and strictly increasing
        # finite edges the population variance is mathematically positive.
        return None
    etas = {}
    w0 = 0.0
    wx0 = 0.0
    for s in range(n_bins - 1):
        w0 += counts[s]
        wx0 += counts[s] * centers[s]
        edge = edges[s + 1]
        if edge < lo or edge > hi:
            continue
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        m0 = wx0 / w0
        m1 = (total_wx - wx0) / w1
        p0 = w0 / total
        p1 = w1 / total
        d = m0 - m1
        etas[s] = p0 * p1 * d * d / var
    if not etas:
        return None
    return etas


def bmax_otsu(payload):
    """Pure Bmax-Otsu decision function.

    payload keys:
      bin_edges      : B+1 strictly increasing finite edges (B >= 1)
      tiles          : non-empty list, row-major order; each tile dict has
                       counts (B nonnegative finite numbers),
                       valid_pixels (int, 0 <= vp <= tile_pixels),
                       tile_pixels (int > 0)
      bmax_cutoff    : 0 < cutoff < 1 (strict > for selection)
      threshold_range: inclusive [lo, hi], lo <= hi

    Returns dict with exactly: status, tile_bmax, selected_tiles,
    split_index, threshold, criterion.
    """
    edges = [float(e) for e in payload['bin_edges']]
    n_bins = len(edges) - 1
    cutoff = float(payload['bmax_cutoff'])
    lo = float(payload['threshold_range'][0])
    hi = float(payload['threshold_range'][1])
    centers = _bin_centers(edges)

    tile_bmax = []
    selected = []
    all_counts = []
    for idx, tile in enumerate(payload['tiles']):
        counts = [float(c) for c in tile['counts']]
        all_counts.append(counts)
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']
        # Eligibility: at least half of the tile pixels valid.
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = _candidate_etas(counts, centers, edges, lo, hi)
        if etas is None:
            tile_bmax.append(None)
            continue
        bmax = max(etas.values())
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(int(idx))

    result = {
        'status': 'NO_BIMODAL_TILE',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }
    if not selected:
        return result

    # Pool selected tiles bin by bin (no averaging of per-tile thresholds).
    pooled = [0.0] * n_bins
    for i in selected:
        cs = all_counts[i]
        for b in range(n_bins):
            pooled[b] += cs[b]

    etas = _candidate_etas(pooled, centers, edges, lo, hi)
    if etas is None:
        return result
    eta_max = max(etas.values())
    best = None
    for s in sorted(etas.keys()):
        if etas[s] >= eta_max - 1e-12:
            best = s
            break
    if best is None:
        return result
    result['status'] = 'OK'
    result['split_index'] = int(best)
    result['threshold'] = float(edges[best + 1])
    result['criterion'] = float(etas[best])
    return result


# ---------------------------------------------------------------------------
# GEE-side helpers (used only from main())
# ---------------------------------------------------------------------------

def _is_transient(exc):
    msg = str(exc).lower()
    return ('429' in msg or 'too many' in msg or 'rate' in msg
            or '500' in msg or '502' in msg or '503' in msg
            or 'timeout' in msg or 'timed out' in msg
            or 'deadline' in msg or 'concurrent' in msg)


def _get_list(items, depth=0):
    """ee.List(items).getInfo() with chunk splitting and backoff on 429s.

    Keeps the number of concurrent server-side aggregations per request small:
    on 'Too many concurrent aggregations' (HTTP 429) the batch is split in
    half (down to single entries) and retried with increasing delays.
    """
    try:
        return ee.List(items).getInfo()
    except ee.ee_exception.EEException as exc:
        if not _is_transient(exc):
            raise
        if len(items) > 1:
            mid = len(items) // 2
            time.sleep(1.0 + depth)
            first = _get_list(items[:mid], depth + 1)
            second = _get_list(items[mid:], depth + 1)
            return list(first) + list(second)
        delay = 2.0
        for attempt in range(8):
            time.sleep(delay)
            try:
                return ee.List(items).getInfo()
            except ee.ee_exception.EEException as exc2:
                if not _is_transient(exc2):
                    raise
                if attempt >= 7:
                    raise
                delay = min(delay * 1.5, 15.0)
        raise RuntimeError('unreachable')


def _collect_tiles(cfg, imgc, reducer, proj):
    """Per-tile histogram and valid-pixel count, row-major, batched getInfo.

    Returns one client-side dict per tile: {'h': <histogram dict>, 'c': <count
    dict>} with the raw reduceRegion dictionaries (output keys are not guessed;
    the sole value is extracted on the client).  Each request carries only a
    few concurrent aggregations to stay within server limits.
    """
    tr = [float(v) for v in cfg['window_transform']]
    ts = int(cfg['tile_size'])
    n_rows = int(cfg['height']) // ts
    n_cols = int(cfg['width']) // ts
    base = {
        'crs': cfg['crs'],
        'crsTransform': cfg['window_transform'],
        'maxPixels': int(cfg['max_pixels']),
        'tileScale': int(cfg['tile_scale']),
        'bestEffort': False,
    }
    entries = []
    for i in range(n_rows):
        for j in range(n_cols):
            xmin = tr[2] + tr[0] * ts * j
            xmax = tr[2] + tr[0] * ts * (j + 1)
            ymax = tr[5] + tr[4] * ts * i
            ymin = tr[5] + tr[4] * ts * (i + 1)
            rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax],
                                         proj=proj, geodesic=False)
            hist = imgc.reduceRegion(reducer=reducer, geometry=rect, **base)
            cnt = imgc.reduceRegion(reducer=ee.Reducer.count(),
                                    geometry=rect, **base)
            entries.append(ee.Dictionary({'h': hist, 'c': cnt}))
    n_tiles = n_rows * n_cols
    if len(entries) != n_tiles:
        raise RuntimeError('tile enumeration mismatch')
    raw = []
    chunk = 2  # 2 tiles x 2 reduceRegion calls = 4 concurrent aggregations
    for k in range(0, n_tiles, chunk):
        part = entries[k:k + chunk]
        got = _get_list(part)
        if not isinstance(got, list) or len(got) != len(part):
            raise RuntimeError('unexpected batched reduction result')
        raw.extend(got)
        time.sleep(0.2)
    return raw


def _extract(d, preferred=None):
    """Sole value of a reduction-result dict (None when missing/empty)."""
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ValueError('unexpected reduction payload')
    if preferred is not None and preferred in d:
        return d[preferred]
    vals = list(d.values())
    if len(vals) == 0:
        return None
    if len(vals) == 1:
        return vals[0]
    raise ValueError('ambiguous reduction result')


def _parse_hist(raw, n_bins, hmin, step):
    """fixedHistogram pairs -> n_bins integer counts (left-edge indexed)."""
    counts = [0] * n_bins
    if raw is None:
        return counts  # missing/null reduction result -> all zero
    if not isinstance(raw, (list, tuple)):
        raise ValueError('malformed histogram payload')
    if len(raw) == 0:
        return counts  # empty reduction result -> all zero
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('malformed histogram entry')
        left = float(item[0])
        cnt = float(item[1])
        if not math.isfinite(left) or not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError('malformed histogram entry')
        idx = int(round((left - hmin) / step))
        if idx < 0 or idx >= n_bins:
            raise ValueError('malformed histogram edge')
        counts[idx] += int(round(cnt))
    return counts


def _jsonable(obj):
    """Convert to plain JSON-safe Python types (NumPy scalars included)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    try:
        import numpy as np
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return _jsonable(obj.tolist())
    except ImportError:
        pass
    return str(obj)


def _fully_masked_zero():
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    # Helper first: initializes the project, verifies the county asset and
    # returns county_mask, jrc_waterclass, jrc_valid_obs.
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    proj = ee.Projection(cfg['crs'])
    hcfg = cfg['histogram']
    hmin = float(hcfg['min'])
    hmax = float(hcfg['max'])
    n_bins = int(hcfg['bins'])
    step = (hmax - hmin) / n_bins
    edges = [hmin + i * step for i in range(n_bins + 1)]
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, n_bins, False).unweighted()
    ts = int(cfg['tile_size'])
    tile_pixels = ts * ts

    # JRC distinctions (full-coverage 0/1 helper images).
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    results = {}
    waters = {}
    for date in ('pre', 'post'):
        # Only VV (already dB); preserve the observation mask; county domain.
        img = ee.Image(cfg[date + '_id']).select('VV')
        imgc = img.updateMask(county)

        raw_tiles = _collect_tiles(cfg, imgc, reducer, proj)
        tile_counts = []
        tile_vp = []
        payload_tiles = []
        for entry in raw_tiles:
            entry = entry if isinstance(entry, dict) else {}
            counts = _parse_hist(_extract(entry.get('h'), 'VV'),
                                 n_bins, hmin, step)
            cval = _extract(entry.get('c'))
            vp = 0 if cval is None else int(round(float(cval)))
            tile_counts.append(counts)
            tile_vp.append(vp)
            payload_tiles.append({'counts': counts,
                                  'valid_pixels': vp,
                                  'tile_pixels': tile_pixels})

        out = bmax_otsu({
            'bin_edges': edges,
            'tiles': payload_tiles,
            'bmax_cutoff': cfg['bmax_cutoff'],
            'threshold_range': cfg['threshold_range'],
        })

        pooled = [0] * n_bins
        for k in out['selected_tiles']:
            cs = tile_counts[k]
            for b in range(n_bins):
                pooled[b] += cs[b]

        results[date] = {
            'status': out['status'],
            'tile_valid_pixels': [int(v) for v in tile_vp],
            'tile_bmax': out['tile_bmax'],
            'selected_tiles': out['selected_tiles'],
            'split_index': out['split_index'],
            'threshold': out['threshold'],
            'criterion': out['criterion'],
            'pooled_histogram_counts': pooled,
        }

        if out['status'] == 'OK':
            # water = VV < threshold (equality is non-water), defined exactly
            # on county pixels valid for this date; valid zeros stay classified.
            waters[date] = imgc.lt(float(out['threshold']))
        else:
            waters[date] = _fully_masked_zero()
        print('DATE', date, results[date]['status'],
              results[date]['threshold'], flush=True)

    if results['pre']['status'] == 'OK' and results['post']['status'] == 'OK':
        flood = (waters['post'].And(waters['pre'].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = _fully_masked_zero()

    images = {'pre_water': waters['pre'],
              'post_water': waters['post'],
              'flood': flood}
    outputs = {}
    for name in cfg['allowed_outputs']:
        outputs[name] = rio.save_raster(images[name], name)
        print('EXPORT', name, flush=True)

    names = ('pre_water', 'post_water', 'flood')
    completed = all(name in outputs
                    and isinstance(outputs[name], dict)
                    and outputs[name].get('status') == 'completed'
                    for name in names)
    both_ok = (results['pre']['status'] == 'OK'
               and results['post']['status'] == 'OK')
    top = 'OK' if (both_ok and completed) else 'NO_BIMODAL_TILE'

    result = {
        'status': top,
        'pre': results['pre'],
        'post': results['post'],
        'outputs': outputs,
    }
    Path('result.json').write_text(
        json.dumps(_jsonable(result), allow_nan=False), encoding='utf-8')
    print('DONE', top, flush=True)


if __name__ == '__main__':
    main()
