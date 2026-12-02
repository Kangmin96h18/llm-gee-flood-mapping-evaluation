import json
import math
from pathlib import Path


def _eta_all(counts, centers, total_var_info):
    pass


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = payload["threshold_range"]
    B = len(edges) - 1
    if B < 1 or not tiles:
        raise ValueError("bad payload")
    for k in range(B):
        if not (edges[k + 1] > edges[k]) or not math.isfinite(edges[k]) or not math.isfinite(edges[k + 1]):
            raise ValueError("bad edges")
    if not (0 < cutoff < 1) or lo > hi:
        raise ValueError("bad params")
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    cands = [s for s in range(0, B - 1) if lo <= edges[s + 1] <= hi]

    def eta_list(counts):
        # returns dict s -> eta for defined candidates
        total = math.fsum(counts)
        npos = sum(1 for c in counts if c > 0)
        if total == 0 or npos < 2:
            return {}
        mean = math.fsum(c * x for c, x in zip(counts, centers)) / total
        var = math.fsum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
        if var <= 0:
            return {}
        out = {}
        cum_n = 0.0
        cum_s = 0.0
        pref_n = []
        pref_s = []
        for c, x in zip(counts, centers):
            cum_n += c
            cum_s += c * x
            pref_n.append(cum_n)
            pref_s.append(cum_s)
        tot_s = cum_n and pref_s[-1]
        for s in cands:
            n0 = pref_n[s]
            n1 = total - n0
            if n0 <= 0 or n1 <= 0:
                continue
            m0 = pref_s[s] / n0
            m1 = (tot_s - pref_s[s]) / n1
            p0 = n0 / total
            p1 = n1 / total
            out[s] = p0 * p1 * (m0 - m1) ** 2 / var
        return out

    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for idx, t in enumerate(tiles):
        counts = [float(c) for c in t["counts"]]
        if len(counts) != B:
            raise ValueError("bad counts")
        v = int(t["valid_pixels"])
        tp = int(t["tile_pixels"])
        if tp <= 0 or v < 0 or v > tp:
            raise ValueError("bad pixels")
        bm = None
        if 2 * v >= tp:
            e = eta_list(counts)
            if e:
                bm = max(e.values())
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(idx)
            for i in range(B):
                pooled[i] += counts[i]
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    e = eta_list(pooled)
    if not e:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    emax = max(e.values())
    best = min(s for s in sorted(e) if e[s] >= emax - 1e-12)
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": int(best), "threshold": float(edges[best + 1]),
            "criterion": float(e[best])}


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    crs = cfg["crs"]
    tr = cfg["window_transform"]
    ts = cfg["tile_size"]
    nt = cfg["width"] // ts
    nrow = cfg["height"] // ts
    hmin, hmax, hb = cfg["histogram"]["min"], cfg["histogram"]["max"], cfg["histogram"]["bins"]
    edges = [hmin + i * ((hmax - hmin) / hb) for i in range(hb + 1)]

    def rect(i, j):
        left = tr[2] + j * ts * tr[0]
        top = tr[5] + i * ts * tr[4]
        return ee.Geometry.Rectangle([left, top + ts * tr[4], left + ts * tr[0], top],
                                     proj=ee.Projection(crs), geodesic=False)

    def rargs(geom):
        return {"geometry": geom, "crs": crs, "crsTransform": tr,
                "maxPixels": cfg["max_pixels"], "tileScale": cfg["tile_scale"],
                "bestEffort": False}

    reducer = ee.Reducer.fixedHistogram(hmin, hmax, hb, False).unweighted()
    images = {d: ee.Image(cfg[d + "_id"]).select("VV").updateMask(county) for d in ("pre", "post")}

    def parse_hist(raw):
        if not raw:
            return [0.0] * hb
        if len(raw) != hb:
            raise ValueError("malformed histogram")
        return [float(r[1]) for r in raw]

    dates = {}
    water = {}
    for d in ("pre", "post"):
        img = images[d]
        validimg = img.mask().rename("valid")
        counts_all, valid_all = [], []
        for i in range(nrow):
            items = []
            for j in range(nt):
                g = rect(i, j)
                h = img.reduceRegion(reducer=reducer, **rargs(g)).get("VV")
                v = validimg.reduceRegion(reducer=ee.Reducer.sum().unweighted(), **rargs(g)).get("valid")
                items.append(ee.Dictionary({"h": h, "v": v}))
            res = ee.List(items).getInfo()
            for r in res:
                counts_all.append(parse_hist(r.get("h")))
                valid_all.append(int(round(r.get("v") or 0)))
        payload = {
            "bin_edges": edges,
            "tiles": [{"counts": c, "valid_pixels": v, "tile_pixels": ts * ts}
                      for c, v in zip(counts_all, valid_all)],
            "bmax_cutoff": cfg["bmax_cutoff"],
            "threshold_range": cfg["threshold_range"],
        }
        r = bmax_otsu(payload)
        pooled = [0.0] * hb
        for k in r["selected_tiles"]:
            for b in range(hb):
                pooled[b] += counts_all[k][b]
        pooled_out = [int(x) if float(x).is_integer() else float(x) for x in pooled]
        dates[d] = {"status": r["status"], "tile_valid_pixels": valid_all,
                    "tile_bmax": r["tile_bmax"], "selected_tiles": r["selected_tiles"],
                    "split_index": r["split_index"], "threshold": r["threshold"],
                    "criterion": r["criterion"], "pooled_histogram_counts": pooled_out}
        if r["status"] == "OK":
            water[d] = img.lt(float(r["threshold"]))
        else:
            water[d] = ee.Image(0).updateMask(ee.Image(0))

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    if both_ok:
        flood = (water["post"].And(water["pre"].Not()).And(permanent.Not())
                 .updateMask(known))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {"pre_water": rio.save_raster(water["pre"], "pre_water"),
               "post_water": rio.save_raster(water["post"], "post_water"),
               "flood": rio.save_raster(flood, "flood")}
    complete = all(isinstance(o, dict) and o.get("status") == "completed" for o in outputs.values())
    result = {"status": "OK" if (both_ok and complete) else "NO_BIMODAL_TILE",
              "pre": dates["pre"], "post": dates["post"], "outputs": outputs}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", result["status"])


if __name__ == "__main__":
    main()
