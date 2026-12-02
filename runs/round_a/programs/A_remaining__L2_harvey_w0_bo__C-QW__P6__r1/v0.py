"""L2: tile-based Bmax-Otsu pre/post flood workflow."""

import json
from pathlib import Path

import ee


def bmax_otsu(payload):
    """Pure Bmax/Otsu computation. No GEE calls, no file/network I/O.

    payload:
      bin_edges      : B+1 strictly increasing finite edges (B >= 1)
      tiles          : non-empty list of dicts, each with counts (B nonnegative
                       finite numbers), valid_pixels (int 0..tile_pixels),
                       tile_pixels (int > 0), in row-major tile order
      bmax_cutoff    : float, 0 < cutoff < 1
      threshold_range: inclusive [lo, hi], lo <= hi

    Returns dict with exactly:
      status, tile_bmax, selected_tiles, split_index, threshold, criterion
    """
    edges = [float(e) for e in payload['bin_edges']]
    nbins = len(edges) - 1
    if nbins < 1:
        raise ValueError('bin_edges must contain at least two edges')
    lo = float(payload['threshold_range'][0])
    hi = float(payload['threshold_range'][1])
    cutoff = float(payload['bmax_cutoff'])

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(nbins)]
    # candidate splits s = 0 .. B-2 with lo <= edge_(s+1) <= hi (inclusive)
    candidates = [s for s in range(nbins - 1) if lo <= edges[s + 1] <= hi]

    def eta_spectrum(counts):
        c = [float(v) for v in counts]
        total = 0.0
        positive = 0
        for v in c:
            total += v
            if v > 0.0:
                positive += 1
        # undefined histogram: total count 0 or fewer than two positive bins
        # (sigma_T^2 exactly zero; apply the rule directly)
        if total == 0.0 or positive < 2:
            return None
        pre_w = [0.0] * (nbins + 1)
        pre_x = [0.0] * (nbins + 1)
        for i in range(nbins):
            pre_w[i + 1] = pre_w[i] + c[i]
            pre_x[i + 1] = pre_x[i] + c[i] * centres[i]
        suf_w = [0.0] * (nbins + 1)
        suf_x = [0.0] * (nbins + 1)
        for i in range(nbins - 1, -1, -1):
            suf_w[i] = suf_w[i + 1] + c[i]
            suf_x[i] = suf_x[i + 1] + c[i] * centres[i]
        mean = pre_x[nbins] / total
        var = 0.0
        for i in range(nbins):
            d = centres[i] - mean
            var += c[i] * d * d
        var /= total
        spectrum = []
        for s in candidates:
            w0 = pre_w[s + 1]
            w1 = suf_w[s + 1]
            if w0 == 0.0 or w1 == 0.0:
                spectrum.append(None)  # undefined candidate split
                continue
            m0 = pre_x[s + 1] / w0
            m1 = suf_x[s + 1] / w1
            d = m0 - m1
            spectrum.append((w0 / total) * (w1 / total) * d * d / var)
        return spectrum

    tiles = list(payload['tiles'])
    tile_bmax = []
    selected_tiles = []
    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        bmax = None
        if 2 * valid_pixels >= tile_pixels:  # eligibility
            spectrum = eta_spectrum(tile['counts'])
            if spectrum is not None:
                defined = [e for e in spectrum if e is not None]
                if defined:
                    bmax = max(defined)
        tile_bmax.append(None if bmax is None else float(bmax))
        if bmax is not None and bmax > cutoff:  # strictly greater
            selected_tiles.append(int(idx))

    if not selected_tiles:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
                'selected_tiles': [], 'split_index': None,
                'threshold': None, 'criterion': None}

    # pool the counts of all selected tiles bin by bin
    pooled = [0.0] * nbins
    for idx in selected_tiles:
        c = tiles[idx]['counts']
        for i in range(nbins):
            pooled[i] += float(c[i])

    spectrum = eta_spectrum(pooled)
    defined = []
    if spectrum is not None:
        defined = [(s, e) for s, e in zip(candidates, spectrum) if e is not None]
    if not defined:
        # unreachable for valid selected tiles (a selected tile guarantees a
        # defined pooled candidate); structured fallback anyway
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
                'selected_tiles': [], 'split_index': None,
                'threshold': None, 'criterion': None}

    eta_max = max(e for _, e in defined)
    split_index = min(s for s, e in defined if e >= eta_max - 1e-12)
    criterion = float(dict(defined)[split_index])
    return {'status': 'OK', 'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': int(split_index),
            'threshold': float(edges[split_index + 1]),
            'criterion': criterion}


def _json_number(value):
    v = float(value)
    r = round(v)
    if abs(v - r) < 1e-9:
        return int(r)
    return v


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    import runner_io_main as rio

    inputs = rio.get_inputs()  # first Earth Engine call; initializes project
    county = inputs['county_mask']
    wc = inputs['jrc_waterclass']
    obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    tr = cfg['window_transform']
    proj = ee.Projection(crs)
    tile_size = int(cfg['tile_size'])
    width = int(cfg['width'])
    height = int(cfg['height'])
    nrows = height // tile_size
    ncols = width // tile_size
    tile_pixels = tile_size * tile_size

    hcfg = cfg['histogram']
    hmin = float(hcfg['min'])
    hmax = float(hcfg['max'])
    nbins = int(hcfg['bins'])
    edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]

    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    def tile_rect(i, j):
        left = tr[2] + (j * tile_size) * tr[0]
        top = tr[5] + (i * tile_size) * tr[4]
        right = left + tile_size * tr[0]
        bottom = top + tile_size * tr[4]
        return ee.Geometry.Rectangle([left, bottom, right, top],
                                     proj=proj, geodesic=False)

    def red_args(geom):
        return {'geometry': geom, 'crs': crs, 'crsTransform': tr,
                'maxPixels': int(cfg['max_pixels']),
                'tileScale': int(cfg['tile_scale']), 'bestEffort': False}

    def parse_histogram(raw):
        zeros = [0.0] * nbins
        if raw is None:
            return zeros
        if not isinstance(raw, (list, tuple)):
            raise ValueError('malformed histogram reduction result')
        if len(raw) == 0:
            return zeros
        counts = [0.0] * nbins
        bw = (hmax - hmin) / nbins
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError('malformed histogram bin entry')
            left = float(item[0])
            cnt = float(item[1])
            idx = int(round((left - hmin) / bw))
            if idx < 0 or idx >= nbins:
                raise ValueError('histogram bin edge out of range')
            counts[idx] = cnt
        return counts

    dates = {}
    for date in ('pre', 'post'):
        vv = ee.Image(cfg[date + '_id']).select('VV')  # already dB, mask kept
        masked = vv.updateMask(county)  # county pixels with VV unmasked
        tiles = []
        for i in range(nrows):
            for j in range(ncols):
                geom = tile_rect(i, j)
                got = ee.Dictionary({
                    'h': masked.reduceRegion(reducer=hist_reducer, **red_args(geom)),
                    'c': masked.reduceRegion(reducer=count_reducer, **red_args(geom)),
                }).getInfo()
                hdict = got.get('h') or {}
                cdict = got.get('c') or {}
                counts = parse_histogram(hdict.get('VV'))
                raw_vp = cdict.get('VV')
                vp = int(round(float(raw_vp))) if raw_vp is not None else 0
                tiles.append({'counts': counts, 'valid_pixels': vp,
                              'tile_pixels': tile_pixels})
        payload = {
            'bin_edges': edges,
            'tiles': tiles,
            'bmax_cutoff': float(cfg['bmax_cutoff']),
            'threshold_range': [float(cfg['threshold_range'][0]),
                                float(cfg['threshold_range'][1])],
        }
        res = bmax_otsu(payload)

        pooled = [0.0] * nbins
        for idx in res['selected_tiles']:
            c = tiles[idx]['counts']
            for k in range(nbins):
                pooled[k] += c[k]

        if res['status'] == 'OK':
            water = masked.lt(float(res['threshold']))  # equality is non-water
        else:
            water = ee.Image.constant(0).rename('VV').updateMask(ee.Image.constant(0))

        dates[date] = {
            'result': res,
            'water': water,
            'entry': {
                'status': res['status'],
                'tile_valid_pixels': [int(t['valid_pixels']) for t in tiles],
                'tile_bmax': res['tile_bmax'],
                'selected_tiles': res['selected_tiles'],
                'split_index': res['split_index'],
                'threshold': res['threshold'],
                'criterion': res['criterion'],
                'pooled_histogram_counts': [_json_number(v) for v in pooled],
            },
        }

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    pre_ok = dates['pre']['result']['status'] == 'OK'
    post_ok = dates['post']['result']['status'] == 'OK'
    if pre_ok and post_ok:
        flood = (dates['post']['water'].And(dates['pre']['water'].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = ee.Image.constant(0).rename('VV').updateMask(ee.Image.constant(0))

    outputs = {}
    for name, img in (('pre_water', dates['pre']['water']),
                      ('post_water', dates['post']['water']),
                      ('flood', flood)):
        outputs[name] = rio.save_raster(img, name)

    exports_ok = all(isinstance(outputs[n], dict) and outputs[n].get('status') == 'completed'
                     for n in ('pre_water', 'post_water', 'flood'))
    top = 'OK' if (pre_ok and post_ok and exports_ok) else 'NO_BIMODAL_TILE'

    result = {'status': top,
              'pre': dates['pre']['entry'],
              'post': dates['post']['entry'],
              'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')
    print('SOLUTION_DONE', top)


if __name__ == '__main__':
    main()
