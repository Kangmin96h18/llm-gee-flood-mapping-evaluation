import json
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

NB = 256
TS = 512


def _eta(counts, centers, s_list):
    """Return dict s -> eta (None if undefined) for the given splits."""
    B = len(counts)
    total = sum(counts)
    pos = sum(1 for c in counts if c > 0)
    if total <= 0 or pos < 2:
        return {s: None for s in s_list}
    mean = sum(c * x for c, x in zip(counts, centers)) / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
    if var <= 0:
        return {s: None for s in s_list}
    out = {}
    cum_n = [0.0] * B
    cum_s = [0.0] * B
    n = 0.0
    sm = 0.0
    for i in range(B):
        n += counts[i]
        sm += counts[i] * centers[i]
        cum_n[i] = n
        cum_s[i] = sm
    for s in s_list:
        n0 = cum_n[s]
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            out[s] = None
            continue
        m0 = cum_s[s] / n0
        m1 = (sm - cum_s[s]) / n1
        p0 = n0 / total
        p1 = n1 / total
        out[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = payload["bmax_cutoff"]
    lo, hi = payload["threshold_range"]
    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(B)]
    splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    tile_bmax = []
    selected = []
    for k, t in enumerate(tiles):
        bm = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            e = _eta(t["counts"], centers, splits)
            vals = [v for v in e.values() if v is not None]
            if vals:
                bm = float(max(vals))
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    pooled = [0.0] * B
    for k in selected:
        for i, c in enumerate(tiles[k]["counts"]):
            pooled[i] += c
    e = _eta(pooled, centers, splits)
    vals = {s: v for s, v in e.items() if v is not None}
    if not vals:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    mx = max(vals.values())
    best = min(s for s, v in vals.items() if v >= mx - 1e-12)
    return {"status": "OK", "tile_bmax": tile_bmax,
            "selected_tiles": selected, "split_index": int(best),
            "threshold": float(edges[best + 1]), "criterion": float(vals[best])}


def _num(x):
    f = float(x)
    if f == int(f):
        return int(f)
    return f


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    tr = cfg['window_transform']
    crs = cfg['crs']
    edges = [-40 + i * (50 / 256) for i in range(NB + 1)]

    def rect(r0, c0, h, w):
        left = tr[2] + c0 * 10
        top = tr[5] - r0 * 10
        return ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def rargs(g):
        return {'geometry': g, 'crs': crs, 'crsTransform': tr,
                'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

    vv = {d: ee.Image(cfg[d + '_id']).select('VV').toDouble().updateMask(county)
          for d in ('pre', 'post')}
    hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()

    def fetch(args):
        d, k = args
        i, j = divmod(k, 8)
        g = rect(TS * i, TS * j, TS, TS)
        img = vv[d]
        for attempt in range(8):
            try:
                r = ee.Dictionary({
                    'h': img.reduceRegion(reducer=hist_red, **rargs(g)),
                    'c': img.reduceRegion(reducer=ee.Reducer.count(), **rargs(g)),
                }).getInfo()
                return r
            except Exception as ex:
                if attempt == 7:
                    raise
                time.sleep(2 + 3 * attempt)

    res = {}
    for d in ('pre', 'post'):
        with ThreadPoolExecutor(max_workers=3) as ex:
            packed = list(ex.map(fetch, [(d, k) for k in range(64)]))
        tiles = []
        valids = []
        for k in range(64):
            raw = (packed[k].get('h') or {}).get('VV')
            counts = [0] * NB
            if raw:
                if len(raw) != NB:
                    raise ValueError('malformed histogram')
                for idx, item in enumerate(raw):
                    if len(item) != 2:
                        raise ValueError('malformed histogram')
                    counts[idx] = _num(item[1])
            cv = (packed[k].get('c') or {}).get('VV')
            v = int(cv or 0)
            valids.append(v)
            tiles.append({'counts': counts, 'valid_pixels': v,
                          'tile_pixels': TS * TS})
        out = bmax_otsu({'bin_edges': edges, 'tiles': tiles,
                         'bmax_cutoff': cfg['bmax_cutoff'],
                         'threshold_range': cfg['threshold_range']})
        pooled = [0] * NB
        for k in out['selected_tiles']:
            for b in range(NB):
                pooled[b] += tiles[k]['counts'][b]
        pooled = [_num(x) for x in pooled]
        res[d] = (out, valids, pooled)

    water = {}
    for d in ('pre', 'post'):
        out = res[d][0]
        if out['status'] == 'OK':
            water[d] = vv[d].lt(out['threshold']).rename('water')
        else:
            water[d] = ee.Image(0).toDouble().updateMask(ee.Image(0)).rename('water')
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both_ok = res['pre'][0]['status'] == 'OK' and res['post'][0]['status'] == 'OK'
    if both_ok:
        flood = (water['post'].And(water['pre'].Not()).And(permanent.Not())
                 .updateMask(known))
    else:
        flood = ee.Image(0).toDouble().updateMask(ee.Image(0))
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}

    def datepart(d):
        out, valids, pooled = res[d]
        return {'status': out['status'], 'tile_valid_pixels': valids,
                'tile_bmax': out['tile_bmax'],
                'selected_tiles': out['selected_tiles'],
                'split_index': out['split_index'], 'threshold': out['threshold'],
                'criterion': out['criterion'],
                'pooled_histogram_counts': pooled}

    done = all(isinstance(o, dict) and o.get('status') == 'completed'
               for o in outputs.values())
    status = 'OK' if (both_ok and done) else 'NO_BIMODAL_TILE'
    result = {'status': status, 'pre': datepart('pre'),
              'post': datepart('post'), 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')


if __name__ == '__main__':
    main()
