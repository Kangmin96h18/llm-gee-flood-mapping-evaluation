import json
from pathlib import Path

import ee
import runner_io_main as rio


def _num(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return int(v)
    f = float(v)
    if f == int(f):
        return int(f)
    return f


def bmax_otsu(payload):
    """Pure Bmax / Otsu tiling calculation. No GEE, no I/O."""
    edges = [float(e) for e in payload["bin_edges"]]
    B = len(edges) - 1
    if B < 1:
        raise ValueError("bin_edges needs at least one bin")
    for i in range(B):
        a, b = edges[i], edges[i + 1]
        if a != a or b != b or abs(a) == float("inf") or abs(b) == float("inf"):
            raise ValueError("bin_edges must be finite")
        if not (b > a):
            raise ValueError("bin_edges must be strictly increasing")

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    trange = payload["threshold_range"]
    lo = float(trange[0])
    hi = float(trange[1])
    if not (lo <= hi):
        raise ValueError("threshold_range must satisfy lo <= hi")
    cutoff = float(payload["bmax_cutoff"])

    tiles = list(payload["tiles"])
    if not tiles:
        raise ValueError("tile list must be non-empty")

    splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    split_set = set(splits)

    def hist_stats(counts):
        total = 0.0
        npos = 0
        for c in counts:
            total += c
            if c > 0.0:
                npos += 1
        if total == 0.0 or npos < 2:
            return None
        mean = 0.0
        for c, x in zip(counts, centers):
            mean += c * x
        mean /= total
        var = 0.0
        for c, x in zip(counts, centers):
            d = x - mean
            var += c * d * d
        var /= total
        if var <= 0.0:
            return None
        return total, var

    def eta_map(counts, stats):
        total, var = stats
        tot_m = 0.0
        for c, x in zip(counts, centers):
            tot_m += c * x
        out = {}
        acc_c = 0.0
        acc_m = 0.0
        for i in range(B - 1):
            acc_c += counts[i]
            acc_m += counts[i] * centers[i]
            if i not in split_set:
                continue
            n0 = acc_c
            n1 = total - n0
            if n0 <= 0.0 or n1 <= 0.0:
                continue
            m0 = acc_m / n0
            m1 = (tot_m - acc_m) / n1
            p0 = n0 / total
            p1 = n1 / total
            out[i] = p0 * p1 * (m0 - m1) ** 2 / var
        return out

    tile_bmax = []
    tile_counts = []
    for t in tiles:
        counts = [float(c) for c in t["counts"]]
        if len(counts) != B:
            raise ValueError("tile counts must have one entry per bin")
        tile_counts.append(counts)
        valid_pixels = int(t["valid_pixels"])
        tile_pixels = int(t["tile_pixels"])
        bm = None
        if tile_pixels > 0 and 2 * valid_pixels >= tile_pixels:
            stats = hist_stats(counts)
            if stats is not None:
                eta = eta_map(counts, stats)
                if eta:
                    bm = max(eta.values())
        tile_bmax.append(bm)

    selected = [i for i, b in enumerate(tile_bmax) if b is not None and b > cutoff]

    pooled = [0.0] * B
    for i in selected:
        counts = tile_counts[i]
        for k in range(B):
            pooled[k] += counts[k]

    status = "NO_BIMODAL_TILE"
    split_index = None
    threshold = None
    criterion = None

    if selected:
        stats = hist_stats(pooled)
        eta = eta_map(pooled, stats) if stats is not None else {}
        if eta:
            eta_max = max(eta.values())
            chosen = None
            for s in splits:
                v = eta.get(s)
                if v is None:
                    continue
                if v >= eta_max - 1e-12:
                    chosen = s
                    break
            if chosen is not None:
                status = "OK"
                split_index = int(chosen)
                threshold = float(edges[chosen + 1])
                criterion = float(eta[chosen])

    if status != "OK":
        selected = []
        split_index = None
        threshold = None
        criterion = None

    return {
        "status": status,
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
        "pooled_histogram_counts": pooled,
    }


def _tile_bounds(transform, row, col, size):
    a = transform[0]
    e = transform[4]
    left = transform[2] + col * size * a
    top = transform[5] + row * size * e
    right = left + size * a
    bottom = top + size * e
    x0, x1 = (left, right) if left <= right else (right, left)
    y0, y1 = (bottom, top) if bottom <= top else (top, bottom)
    return [x0, y0, x1, y1]


def _parse_histogram(raw, nbins, hmin, hmax):
    counts = [0] * nbins
    if raw is None:
        return counts
    if len(raw) == 0:
        return counts
    spread = hmax - hmin
    if len(raw) != nbins:
        raise ValueError("malformed histogram: unexpected bin count")
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram row")
        left = float(pair[0])
        cnt = float(pair[1])
        if cnt != cnt or cnt < 0:
            raise ValueError("malformed histogram count")
        idx = int(round((left - hmin) * nbins / spread))
        if idx < 0 or idx >= nbins:
            raise ValueError("malformed histogram bin edge")
        counts[idx] = cnt
    return counts


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    crs = cfg["crs"]
    transform = [float(v) for v in cfg["window_transform"]]
    proj = ee.Projection(crs)

    hist_cfg = cfg["histogram"]
    hmin = float(hist_cfg["min"])
    hmax = float(hist_cfg["max"])
    nbins = int(hist_cfg["bins"])
    bin_edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]

    tile_size = int(cfg.get("tile_size", 512))
    nrows = int(cfg["height"]) // tile_size
    ncols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size
    max_pixels = cfg.get("max_pixels", 100000000)
    tile_scale = cfg.get("tile_scale", 4)
    bmax_cutoff = cfg["bmax_cutoff"]
    threshold_range = cfg["threshold_range"]

    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    combined = hist_reducer.combine(ee.Reducer.count().unweighted(), sharedInputs=False)

    dates = ("pre", "post")
    date_results = {}
    water = {}

    for date in dates:
        image = ee.Image(cfg[date + "_id"]).select("VV")
        masked = image.updateMask(county)
        valid_band = ee.Image.constant(1).rename("valid").updateMask(masked.mask())
        stack = masked.addBands(valid_band)

        tiles = []
        for row in range(nrows):
            for col in range(ncols):
                bounds = _tile_bounds(transform, row, col, tile_size)
                geom = ee.Geometry.Rectangle(bounds, proj=proj, geodesic=False)
                reduced = stack.reduceRegion(
                    reducer=combined,
                    geometry=geom,
                    crs=crs,
                    crsTransform=transform,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False,
                ).getInfo() or {}
                counts = _parse_histogram(reduced.get("histogram"), nbins, hmin, hmax)
                vp = reduced.get("count")
                vp = 0 if vp is None else int(round(float(vp)))
                tiles.append({"counts": counts, "valid_pixels": vp, "tile_pixels": tile_pixels})

        payload = {
            "bin_edges": bin_edges,
            "tiles": tiles,
            "bmax_cutoff": bmax_cutoff,
            "threshold_range": threshold_range,
        }
        analysis = bmax_otsu(payload)

        if analysis["status"] == "OK":
            w = masked.lt(float(analysis["threshold"]))
        else:
            w = masked.multiply(0).updateMask(ee.Image(0))

        water[date] = w
        date_results[date] = {
            "status": analysis["status"],
            "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles],
            "tile_bmax": [None if b is None else float(b) for b in analysis["tile_bmax"]],
            "selected_tiles": [int(i) for i in analysis["selected_tiles"]],
            "split_index": None if analysis["split_index"] is None else int(analysis["split_index"]),
            "threshold": None if analysis["threshold"] is None else float(analysis["threshold"]),
            "criterion": None if analysis["criterion"] is None else float(analysis["criterion"]),
            "pooled_histogram_counts": [_num(c) for c in analysis["pooled_histogram_counts"]],
        }

    known = (
        jrc_waterclass.eq(1)
        .Or(jrc_waterclass.eq(2))
        .Or(jrc_waterclass.eq(3))
        .unmask(0)
        .gt(0)
        .Or(
            jrc_waterclass.mask()
            .Not()
            .And(jrc_valid_obs.gt(0))
            .unmask(0)
            .gt(0)
        )
    )
    permanent = jrc_waterclass.eq(3).unmask(0)

    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
    )

    images = {"pre_water": water["pre"], "post_water": water["post"], "flood": flood}
    outputs = {}
    for name in cfg.get("allowed_outputs", ["pre_water", "post_water", "flood"]):
        outputs[name] = rio.save_raster(images[name], name)

    export_ok = all(
        isinstance(outputs.get(name), dict) and outputs[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )
    dates_ok = all(date_results[d]["status"] == "OK" for d in dates)

    result = {
        "status": "OK" if (dates_ok and export_ok) else "NO_BIMODAL_TILE",
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE", cfg.get("task_id"), result["status"])


if __name__ == "__main__":
    main()
