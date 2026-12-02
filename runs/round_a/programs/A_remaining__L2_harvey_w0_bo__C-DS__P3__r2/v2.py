"""Tile-based Bmax-Otsu pre/post flood workflow (task L2)."""

import json
import time
from pathlib import Path

import ee


# ---------------------------------------------------------------------------
# Pure calculation
# ---------------------------------------------------------------------------
def bmax_otsu(payload):
    """Pure per-tile Bmax / pooled-Otsu computation (no GEE, no I/O)."""
    edges = [float(e) for e in payload['bin_edges']]
    tiles = list(payload['tiles'])
    cutoff = float(payload['bmax_cutoff'])
    lo = float(payload['threshold_range'][0])
    hi = float(payload['threshold_range'][1])

    nbins = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(nbins)]
    candidates = [s for s in range(nbins - 1) if lo <= edges[s + 1] <= hi]

    def eta_pairs(counts):
        vals = [float(c) for c in list(counts)[:nbins]]
        if len(vals) < nbins:
            vals.extend([0.0] * (nbins - len(vals)))

        total = 0.0
        for c in vals:
            total += c
        if total <= 0.0:
            return None

        positive = 0
        for c in vals:
            if c > 0.0:
                positive += 1
        if positive < 2:
            return None

        total_mx = 0.0
        for c, x in zip(vals, centres):
            total_mx += c * x
        mean = total_mx / total

        var = 0.0
        for c, x in zip(vals, centres):
            var += c * (x - mean) ** 2
        var /= total
        if not (var > 0.0):
            return None

        pre_c = [0.0] * (nbins + 1)
        pre_m = [0.0] * (nbins + 1)
        for i in range(nbins):
            pre_c[i + 1] = pre_c[i] + vals[i]
            pre_m[i + 1] = pre_m[i] + vals[i] * centres[i]

        out = []
        for s in candidates:
            c0 = pre_c[s + 1]
            c1 = total - c0
            if c0 <= 0.0 or c1 <= 0.0:
                continue
            m0 = pre_m[s + 1] / c0
            m1 = (total_mx - pre_m[s + 1]) / c1
            p0 = c0 / total
            p1 = c1 / total
            eta = p0 * p1 * (m0 - m1) ** 2 / var
            out.append((s, eta))
        return out

    # --- per tile Bmax -----------------------------------------------------
    tile_bmax = []
    for tile in tiles:
        valid = int(tile['valid_pixels'])
        tpix = int(tile['tile_pixels'])
        if 2 * valid < tpix:
            tile_bmax.append(None)
            continue
        pairs = eta_pairs(tile['counts'])
        if not pairs:
            tile_bmax.append(None)
            continue
        best = None
        for _, eta in pairs:
            if best is None or eta > best:
                best = eta
        tile_bmax.append(float(best))

    # --- selection ---------------------------------------------------------
    selected = [i for i, b in enumerate(tile_bmax)
                if b is not None and b > cutoff]

    # --- pooling -----------------------------------------------------------
    pooled = [0.0] * nbins
    for i in selected:
        counts = list(tiles[i]['counts'])
        for k in range(nbins):
            if k < len(counts):
                pooled[k] += float(counts[k])

    pooled_pairs = eta_pairs(pooled) if selected else None

    if not selected or not pooled_pairs:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
            'pooled_histogram_counts': [0.0] * nbins,
        }

    # --- pooled Otsu split -------------------------------------------------
    eta_max = None
    for _, eta in pooled_pairs:
        if eta_max is None or eta > eta_max:
            eta_max = eta

    chosen_s = None
    chosen_eta = None
    for s, eta in pooled_pairs:  # increasing s
        if eta >= eta_max - 1e-12:
            chosen_s = s
            chosen_eta = eta
            break

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(i) for i in selected],
        'split_index': int(chosen_s),
        'threshold': float(edges[chosen_s + 1]),
        'criterion': float(chosen_eta),
        'pooled_histogram_counts': pooled,
    }


# ---------------------------------------------------------------------------
# Server fetch helper (avoids too many concurrent aggregations)
# ---------------------------------------------------------------------------
def _fetch(objs, chunk=8):
    out = []
    i = 0
    attempts = 0
    n = len(objs)
    while i < n:
        part = objs[i:i + chunk]
        try:
            vals = ee.List(part).getInfo()
            out.extend(vals if isinstance(vals, list) else [vals])
            i += len(part)
            attempts = 0
        except Exception:
            attempts += 1
            if len(part) > 1:
                chunk = max(1, len(part) // 2)
            else:
                if attempts > 8:
                    raise
                time.sleep(min(30, 2 * attempts))
    return out


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
def main():
    import runner_io_main as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    inputs = rio.get_inputs()
    county = inputs['county_mask']
    jrc_wc = inputs['jrc_waterclass']
    jrc_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    tr_raw = cfg['window_transform']
    tr = [float(v) for v in tr_raw]
    width = int(cfg['width'])
    height = int(cfg['height'])
    tile_size = int(cfg.get('tile_size', 512))
    cutoff = float(cfg['bmax_cutoff'])
    lo, hi = [float(v) for v in cfg['threshold_range']]

    hist_cfg = cfg['histogram']
    hmin = float(hist_cfg['min'])
    hmax = float(hist_cfg['max'])
    nbins = int(hist_cfg['bins'])
    step = (hmax - hmin) / float(nbins)
    edges = [hmin + i * step for i in range(nbins + 1)]

    max_pixels = int(cfg.get('max_pixels', 100000000))
    tile_scale = int(cfg.get('tile_scale', 4))

    proj = ee.Projection(crs)
    pix_x = abs(tr[0])
    pix_y = abs(tr[4])
    nx = width // tile_size
    ny = height // tile_size
    tile_pixels = tile_size * tile_size

    def tile_rect(i, j):
        left = tr[2] + j * tile_size * pix_x
        top = tr[5] - i * tile_size * pix_y
        return ee.Geometry.Rectangle(
            [left, top - tile_size * pix_y, left + tile_size * pix_x, top],
            proj=proj, geodesic=False)

    def rargs(geom):
        return {
            'geometry': geom,
            'crs': crs,
            'crsTransform': tr_raw,
            'maxPixels': max_pixels,
            'tileScale': tile_scale,
            'bestEffort': False,
        }

    hist_red = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    cnt_red = ee.Reducer.count()
    combined = hist_red.combine(cnt_red, sharedInputs=False)

    # --- satellite images (VV only, county-masked) -------------------------
    images = {}
    for date in ('pre', 'post'):
        images[date] = (ee.Image(cfg[date + '_id'])
                        .select('VV')
                        .toDouble()
                        .updateMask(county))

    def parse_tile_result(d):
        counts = [0.0] * nbins
        valid = 0
        if not isinstance(d, dict):
            return counts, 0
        for _, v in d.items():
            if isinstance(v, list):
                if v and isinstance(v[0], (list, tuple)):
                    for pair in v:
                        if pair is None:
                            continue
                        left = float(pair[0])
                        c = float(pair[1])
                        k = int(round((left - hmin) / step))
                        if 0 <= k < nbins:
                            counts[k] = c
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                try:
                    valid = int(v)
                except Exception:
                    valid = 0
        return counts, valid

    # --- per date reductions + pure computation ----------------------------
    date_records = {}

    for date in ('pre', 'post'):
        base = images[date]
        two = base.addBands(base.rename('VVc')).select(['VV', 'VVc'])

        tasks = []
        for i in range(ny):
            for j in range(nx):
                tasks.append(two.reduceRegion(
                    reducer=combined,
                    **rargs(tile_rect(i, j))))

        raw = _fetch(tasks)

        tile_payloads = []
        valid_list = []

        for idx in range(ny * nx):
            d = raw[idx] if idx < len(raw) else None
            counts, valid = parse_tile_result(d)
            valid_list.append(int(valid))
            tile_payloads.append({
                'counts': counts,
                'valid_pixels': int(valid),
                'tile_pixels': tile_pixels,
            })

        payload = {
            'bin_edges': edges,
            'tiles': tile_payloads,
            'bmax_cutoff': cutoff,
            'threshold_range': [lo, hi],
        }
        res = bmax_otsu(payload)

        pooled_out = []
        for c in res['pooled_histogram_counts']:
            fc = float(c)
            pooled_out.append(int(fc) if fc.is_integer() else fc)

        tile_bmax_out = []
        for b in res['tile_bmax']:
            tile_bmax_out.append(None if b is None else float(b))

        date_records[date] = {
            'status': res['status'],
            'tile_valid_pixels': [int(v) for v in valid_list],
            'tile_bmax': tile_bmax_out,
            'selected_tiles': [int(s) for s in res['selected_tiles']],
            'split_index': (None if res['split_index'] is None
                            else int(res['split_index'])),
            'threshold': (None if res['threshold'] is None
                          else float(res['threshold'])),
            'criterion': (None if res['criterion'] is None
                          else float(res['criterion'])),
            'pooled_histogram_counts': pooled_out,
        }

    pre_ok = date_records['pre']['status'] == 'OK'
    post_ok = date_records['post']['status'] == 'OK'

    # --- classification images --------------------------------------------
    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    water = {}
    for date in ('pre', 'post'):
        if date_records[date]['status'] == 'OK':
            thr = float(date_records[date]['threshold'])
            water[date] = images[date].lt(thr).rename('water')
        else:
            water[date] = empty.rename('water')

    if pre_ok and post_ok:
        pre_w = water['pre']
        post_w = water['post']

        in_class = jrc_wc.eq(1).Or(jrc_wc.eq(2)).Or(jrc_wc.eq(3)).unmask(0)
        known = in_class.Or(jrc_wc.mask().Not().And(jrc_obs.gt(0)).unmask(0))
        permanent = jrc_wc.eq(3).unmask(0)

        flood = (post_w.And(pre_w.Not())
                 .And(permanent.Not())
                 .updateMask(known)
                 .rename('flood'))
    else:
        flood = empty.rename('flood')

    # --- exports -----------------------------------------------------------
    outputs = {
        'pre_water': rio.save_raster(water['pre'], 'pre_water'),
        'post_water': rio.save_raster(water['post'], 'post_water'),
        'flood': rio.save_raster(flood, 'flood'),
    }

    def receipt_ok(receipt):
        return isinstance(receipt, dict) and receipt.get('status') == 'completed'

    exports_ok = all(receipt_ok(r) for r in outputs.values())
    status = 'OK' if (pre_ok and post_ok and exports_ok) else 'NO_BIMODAL_TILE'

    result = {
        'status': status,
        'pre': date_records['pre'],
        'post': date_records['post'],
        'outputs': outputs,
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False),
        encoding='utf-8')

    print('L2_DONE', cfg.get('task_id'), status)


if __name__ == '__main__':
    main()
