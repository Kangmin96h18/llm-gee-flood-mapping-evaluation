import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def _eta_all(counts, centers, lo, hi, edges):
    """Return list of (s, eta) for defined candidate splits; None if whole hist undefined."""
    c = np.asarray(counts, dtype=float)
    total = float(c.sum())
    if total == 0 or int(np.count_nonzero(c > 0)) < 2:
        return []
    mu = float((c * centers).sum() / total)
    var = float((c * (centers - mu) ** 2).sum() / total)
    if not var > 0:
        return []
    cn = np.cumsum(c)
    cs = np.cumsum(c * centers)
    S = float(cs[-1])
    out = []
    B = len(c)
    for s in range(0, B - 1):
        t = edges[s + 1]
        if not (lo <= t <= hi):
            continue
        n0 = float(cn[s])
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = float(cs[s]) / n0
        m1 = (S - float(cs[s])) / n1
        P0 = n0 / total
        P1 = n1 / total
        out.append((s, P0 * P1 * (m0 - m1) ** 2 / var))
    return out


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = payload["bmax_cutoff"]
    lo, hi = payload["threshold_range"]
    B = len(edges) - 1
    centers = np.array([(edges[i] + edges[i + 1]) / 2 for i in range(B)])
    tile_bmax = []
    selected = []
    for k, t in enumerate(tiles):
        bm = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            r = _eta_all(t["counts"], centers, lo, hi, edges)
            if r:
                bm = float(max(e for _, e in r))
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
    res = {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
           "selected_tiles": [], "split_index": None,
           "threshold": None, "criterion": None}
    if not selected:
        return res
    pooled = np.zeros(B, dtype=float)
    for k in selected:
        pooled += np.asarray(tiles[k]["counts"], dtype=float)
    r = _eta_all(pooled, centers, lo, hi, edges)
    if not r:
        res["selected_tiles"] = []
        return res
    emax = max(e for _, e in r)
    for s, e in r:
        if e >= emax - 1e-12:
            res.update(status="OK", selected_tiles=selected, split_index=int(s),
                       threshold=float(edges[s + 1]), criterion=float(e))
            return res
    return res


def main():
    import ee
    import runner_io_main as rio
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    tr = cfg["window_transform"]
    crs = cfg["crs"]
    TS = cfg["tile_size"]
    hmin, hmax, nb = cfg["histogram"]["min"], cfg["histogram"]["max"], cfg["histogram"]["bins"]
    edges = [hmin + i * ((hmax - hmin) / nb) for i in range(nb + 1)]

    def rect(row, col, h, w):
        left = tr[2] + col * 10
        top = tr[5] - row * 10
        return ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top],
                                     proj=ee.Projection(crs), geodesic=False)

    def rargs(geom):
        return {"geometry": geom, "crs": crs, "crsTransform": tr,
                "maxPixels": 100000000, "tileScale": 4, "bestEffort": False}

    vv = {d: ee.Image(cfg[d + "_id"]).select("VV").updateMask(county) for d in ("pre", "post")}

    def tile_job(args):
        d, k = args
        i, j = divmod(k, 8)
        g = rect(TS * i, TS * j, TS, TS)
        h = vv[d].reduceRegion(reducer=ee.Reducer.fixedHistogram(hmin, hmax, nb, False).unweighted(), **rargs(g))
        c = vv[d].reduceRegion(reducer=ee.Reducer.count().unweighted(), **rargs(g))
        out = ee.Dictionary({"h": h, "c": c}).getInfo()
        raw = out["h"].get("VV") if out.get("h") else None
        if raw is None or len(raw) == 0:
            counts = [0] * nb
        else:
            if len(raw) != nb:
                raise ValueError("malformed histogram")
            counts = []
            for row in raw:
                if len(row) != 2:
                    raise ValueError("malformed histogram")
                v = float(row[1])
                counts.append(int(v) if v == int(v) else v)
        cv = out["c"].get("VV") if out.get("c") else 0
        return counts, int(cv or 0)

    dates = {}
    for d in ("pre", "post"):
        with ThreadPoolExecutor(max_workers=8) as ex:
            rs = list(ex.map(tile_job, [(d, k) for k in range(64)]))
        tiles = [{"counts": c, "valid_pixels": v, "tile_pixels": TS * TS} for c, v in rs]
        res = bmax_otsu({"bin_edges": edges, "tiles": tiles,
                         "bmax_cutoff": cfg["bmax_cutoff"],
                         "threshold_range": cfg["threshold_range"]})
        pooled = [0] * nb
        for k in res["selected_tiles"]:
            for b in range(nb):
                pooled[b] += tiles[k]["counts"][b]
        dates[d] = {"status": res["status"],
                    "tile_valid_pixels": [t["valid_pixels"] for t in tiles],
                    "tile_bmax": res["tile_bmax"],
                    "selected_tiles": res["selected_tiles"],
                    "split_index": res["split_index"],
                    "threshold": res["threshold"],
                    "criterion": res["criterion"],
                    "pooled_histogram_counts": pooled}

    masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    water = {}
    for d in ("pre", "post"):
        if dates[d]["status"] == "OK":
            water[d] = vv[d].lt(dates[d]["threshold"])
        else:
            water[d] = masked
    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    if all(dates[d]["status"] == "OK" for d in dates):
        flood = water["post"].And(water["pre"].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = masked
    outputs = {"pre_water": rio.save_raster(water["pre"], "pre_water"),
               "post_water": rio.save_raster(water["post"], "post_water"),
               "flood": rio.save_raster(flood, "flood")}
    ok = all(dates[d]["status"] == "OK" for d in dates) and all(
        isinstance(o, dict) and o.get("status") == "completed" for o in outputs.values())
    result = {"status": "OK" if ok else "NO_BIMODAL_TILE",
              "pre": dates["pre"], "post": dates["post"], "outputs": outputs}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
