import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _eta_all(counts, centers):
    """eta for every split s=0..B-2, NaN where undefined; None if whole histogram undefined."""
    c = np.asarray(counts, dtype=np.float64)
    x = np.asarray(centers, dtype=np.float64)
    total = float(c.sum())
    if total <= 0 or int(np.count_nonzero(c > 0)) < 2:
        return None
    mu = float((c * x).sum()) / total
    d = x - mu
    var = float((c * d * d).sum()) / total
    if var <= 0:
        return None
    n0 = np.cumsum(c)[:-1]
    s0 = np.cumsum(c * d)[:-1]
    n1 = np.cumsum(c[::-1])[::-1][1:]
    s1 = np.cumsum((c * d)[::-1])[::-1][1:]
    eta = np.full(n0.shape, np.nan)
    ok = (n0 > 0) & (n1 > 0)
    if ok.any():
        nn = n0[ok] + n1[ok]
        p0 = n0[ok] / nn
        p1 = n1[ok] / nn
        m0 = s0[ok] / n0[ok]
        m1 = s1[ok] / n1[ok]
        eta[ok] = p0 * p1 * (m0 - m1) ** 2 / var
    return eta


def _candidates(edges, lo, hi):
    B = len(edges) - 1
    return [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = payload["threshold_range"]
    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    cands = _candidates(edges, lo, hi)

    tile_bmax = []
    selected = []
    for idx, t in enumerate(tiles):
        bm = None
        if 2 * int(t["valid_pixels"]) >= int(t["tile_pixels"]):
            eta = _eta_all(t["counts"], centers)
            if eta is not None and cands:
                vals = eta[cands]
                vals = vals[~np.isnan(vals)]
                if vals.size:
                    bm = float(vals.max())
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(idx)

    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}

    pooled = np.zeros(B, dtype=np.float64)
    for idx in selected:
        pooled += np.asarray(tiles[idx]["counts"], dtype=np.float64)
    eta = _eta_all(pooled, centers)
    best = None
    if eta is not None and cands:
        vals = [(s, eta[s]) for s in cands if not np.isnan(eta[s])]
        if vals:
            emax = max(v for _, v in vals)
            for s, v in vals:
                if v >= emax - 1e-12:
                    best = (s, float(v))
                    break
    if best is None:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    s, crit = best
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": int(s), "threshold": float(edges[s + 1]),
            "criterion": crit}


def _num(v):
    v = float(v)
    return int(v) if v == int(v) else v


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    tr = cfg["window_transform"]
    crs = cfg["crs"]
    ts = cfg["tile_size"]
    hmin, hmax, nb = cfg["histogram"]["min"], cfg["histogram"]["max"], cfg["histogram"]["bins"]
    edges = [hmin + i * (hmax - hmin) / nb for i in range(nb + 1)]
    tile_pixels = ts * ts
    ntile = cfg["width"] // ts

    def rect(i, j):
        left = tr[2] + j * ts * 10
        top = tr[5] - i * ts * 10
        return ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def args(geom):
        return {"geometry": geom, "crs": crs, "crsTransform": tr,
                "maxPixels": cfg["max_pixels"], "tileScale": cfg["tile_scale"],
                "bestEffort": False}

    images = {d: ee.Image(cfg[d + "_id"]).select("VV").toDouble().updateMask(county)
              for d in ("pre", "post")}
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nb, False).unweighted()
    cnt_reducer = ee.Reducer.count().unweighted()

    def tile_job(date, k):
        i, j = divmod(k, ntile)
        g = rect(i, j)
        img = images[date]
        h = img.reduceRegion(reducer=hist_reducer, **args(g)).getInfo()
        c = img.reduceRegion(reducer=cnt_reducer, **args(g)).getInfo()
        raw = (h or {}).get("VV")
        counts = [0.0] * nb
        if raw:
            if len(raw) != nb:
                raise ValueError("malformed histogram")
            for n, row in enumerate(raw):
                if len(row) != 2:
                    raise ValueError("malformed histogram")
                counts[n] = float(row[1])
        valid = int(round(float((c or {}).get("VV") or 0)))
        return {"counts": counts, "valid_pixels": valid, "tile_pixels": tile_pixels}

    results, tiles_by_date = {}, {}
    for d in ("pre", "post"):
        with ThreadPoolExecutor(max_workers=8) as ex:
            tiles = list(ex.map(lambda k: tile_job(d, k), range(ntile * ntile)))
        tiles_by_date[d] = tiles
        results[d] = bmax_otsu({"bin_edges": edges, "tiles": tiles,
                                "bmax_cutoff": cfg["bmax_cutoff"],
                                "threshold_range": cfg["threshold_range"]})

    water = {}
    for d in ("pre", "post"):
        r = results[d]
        if r["status"] == "OK":
            water[d] = images[d].lt(r["threshold"])
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))

    both_ok = all(results[d]["status"] == "OK" for d in ("pre", "post"))
    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if both_ok:
        flood = (water["post"].And(water["pre"].Not()).And(permanent.Not())
                 .updateMask(known))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {"pre_water": rio.save_raster(water["pre"], "pre_water"),
               "post_water": rio.save_raster(water["post"], "post_water"),
               "flood": rio.save_raster(flood, "flood")}

    out = {"status": "OK" if both_ok else "NO_BIMODAL_TILE"}
    for d in ("pre", "post"):
        r = results[d]
        pooled = [0.0] * nb
        for idx in r["selected_tiles"]:
            cs = tiles_by_date[d][idx]["counts"]
            pooled = [a + b for a, b in zip(pooled, cs)]
        out[d] = {
            "status": r["status"],
            "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles_by_date[d]],
            "tile_bmax": r["tile_bmax"],
            "selected_tiles": [int(x) for x in r["selected_tiles"]],
            "split_index": r["split_index"],
            "threshold": r["threshold"],
            "criterion": r["criterion"],
            "pooled_histogram_counts": [_num(v) for v in pooled],
        }
    out["outputs"] = outputs
    Path("result.json").write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
    print("DONE", out["status"])


if __name__ == "__main__":
    main()
