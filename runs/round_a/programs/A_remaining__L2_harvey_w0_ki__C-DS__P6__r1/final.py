import json
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure Kittler-Illingworth threshold selection (no GEE, no I/O).
# ---------------------------------------------------------------------------
def kittler_split(counts, bin_edges, threshold_range):
    """Select a Kittler split of a histogram.

    counts            : B finite non-negative counts (fractional allowed)
    bin_edges         : B+1 strictly increasing finite bin edges
    threshold_range   : (lo, hi) inclusive range of admissible boundary values

    Returns dict with exactly: status, split_index, threshold, criterion.
    """
    counts = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    B = len(counts)
    if B < 1 or len(edges) != B + 1:
        raise ValueError("counts and bin_edges have inconsistent lengths")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    no_result = {"status": "NO_VALID_SPLIT", "split_index": None,
                 "threshold": None, "criterion": None}

    total = 0.0
    for c in counts:
        total += c
    if not (total > 0.0):
        return dict(no_result)

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    # prefix sums: count, count*x, count*x^2 and number of positively counted bins
    n = [0.0] * (B + 1)
    s1 = [0.0] * (B + 1)
    s2 = [0.0] * (B + 1)
    pos = [0] * (B + 1)
    for i in range(B):
        c = counts[i]
        x = centres[i]
        n[i + 1] = n[i] + c
        s1[i + 1] = s1[i] + c * x
        s2[i + 1] = s2[i] + c * x * x
        pos[i + 1] = pos[i] + (1 if c > 0.0 else 0)

    criteria = {}
    for s in range(B - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue
        n0 = n[s + 1]
        n1 = total - n0
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        # a class has non-positive variance exactly when fewer than two of its
        # bins carry a positive count
        if pos[s + 1] < 2 or (pos[B] - pos[s + 1]) < 2:
            continue
        m0 = s1[s + 1] / n0
        v0 = s2[s + 1] / n0 - m0 * m0
        m1 = (s1[B] - s1[s + 1]) / n1
        v1 = (s2[B] - s2[s + 1]) / n1 - m1 * m1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(j):
            continue
        criteria[s] = j

    if not criteria:
        return dict(no_result)

    j_min = min(criteria.values())
    best = None
    for s in sorted(criteria.keys()):
        if criteria[s] <= j_min + 1e-12:
            best = s
            break
    if best is None:
        return dict(no_result)

    return {"status": "OK",
            "split_index": int(best),
            "threshold": float(edges[best + 1]),
            "criterion": float(criteria[best])}


# ---------------------------------------------------------------------------
# helpers (GEE usage only inside functions called from main)
# ---------------------------------------------------------------------------
def _window_rectangle(ee, cfg):
    a, b, c, d, e, f = [float(v) for v in cfg["window_transform"]]
    w = float(cfg["width"])
    h = float(cfg["height"])
    xs = [c, c + a * w, c + b * h, c + a * w + b * h]
    ys = [f, f + e * h, f + d * w, f + d * w + e * h]
    coords = [min(xs), min(ys), max(xs), max(ys)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg["crs"]),
                                 geodesic=False)


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": cfg.get("tile_scale", 4),
        "bestEffort": False,
    }


def _parse_counts(raw, lo, step, nbins):
    """Turn a GEE fixedHistogram payload into a list of nbins counts."""
    counts = [0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram payload")
    if len(raw) == 0:
        return counts
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left, count = entry[0], entry[1]
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("malformed histogram entry")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram entry")
        idx = int(round((left - lo) / step))
        if idx < 0 or idx >= nbins or abs(lo + idx * step - left) > 1e-6:
            raise ValueError("histogram bucket outside the expected layout")
        if float(count).is_integer():
            counts[idx] += int(count)
        else:
            counts[idx] += count
    return counts


def _empty_water(ee):
    """A zero-valued image that is masked everywhere."""
    return ee.Image.constant(0).toDouble().selfMask().rename("water")


# ---------------------------------------------------------------------------
# main flow
# ---------------------------------------------------------------------------
def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hist = cfg["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    nbins = int(hist["bins"])
    step = (hmax - hmin) / nbins
    edges = [hmin + i * step for i in range(nbins + 1)]
    threshold_range = (float(cfg["threshold_range"][0]),
                       float(cfg["threshold_range"][1]))

    geometry = _window_rectangle(ee, cfg)
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    rargs = _reduction_args(cfg, geometry)

    images = {}
    for date in ("pre", "post"):
        images[date] = (ee.Image(cfg[date + "_id"]).select("VV").toDouble()
                        .updateMask(county).rename("VV"))

    dates = {}
    water = {}
    for date in ("pre", "post"):
        img = images[date]
        info = img.reduceRegion(reducer=reducer, **rargs).getInfo()
        raw = None
        if isinstance(info, dict):
            if "VV" in info:
                raw = info["VV"]
            elif len(info) == 1:
                raw = list(info.values())[0]
        counts = _parse_counts(raw, hmin, step, nbins)
        split = kittler_split(counts, edges, threshold_range)
        dates[date] = {
            "status": split["status"],
            "split_index": split["split_index"],
            "threshold": split["threshold"],
            "criterion": split["criterion"],
            "histogram_counts": counts,
        }
        if split["status"] == "OK":
            water[date] = img.lt(split["threshold"])
        else:
            water[date] = _empty_water(ee)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    in_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).gt(0)
    unknown_class = wc.mask().Not().And(obs.gt(0)).unmask(0).gt(0)
    known = in_class.Or(unknown_class).unmask(0).gt(0)
    permanent = wc.eq(3).unmask(0).gt(0)

    mask_pre = images["pre"].mask().unmask(0).gt(0)
    mask_post = images["post"].mask().unmask(0).gt(0)

    # flood is defined where the county, both VV observations and JRC are known;
    # permanent water is excluded from the flood value, not from the domain
    domain = mask_pre.And(mask_post).And(known)

    flood = (water["post"]
             .And(water["pre"].Not())
             .And(permanent.Not())
             .updateMask(domain))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_ok = (dates["pre"]["status"] == "OK"
              and dates["post"]["status"] == "OK"
              and all(o.get("status") == "completed" for o in outputs.values()))

    result = {
        "task_id": cfg["task_id"],
        "status": "OK" if all_ok else "NO_VALID_SPLIT",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False),
                                   encoding="utf-8")
    print("L2_DONE", cfg["task_id"], result["status"])


if __name__ == "__main__":
    main()
