"""L2 global Kittler pre/post flood workflow (task card contract `kittler_main`)."""

import json
import math
from pathlib import Path

import ee

_ALL_ZERO_SPLIT = {
    "status": "NO_VALID_SPLIT",
    "split_index": None,
    "threshold": None,
    "criterion": None,
}


def kittler_split(counts, bin_edges, threshold_range):
    """Global Kittler (minimum-error) threshold for a fixed-bin histogram.

    ``counts`` holds B finite non-negative bin counts, ``bin_edges`` holds the
    B + 1 increasing bin edges.  Candidate splits are restricted to boundaries
    inside the inclusive ``threshold_range``.  Returns a dict with exactly the
    keys ``status``, ``split_index``, ``threshold`` and ``criterion``.
    """
    cs = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    n_bins = len(cs)
    if n_bins < 1 or len(edges) != n_bins + 1:
        return dict(_ALL_ZERO_SPLIT)
    for value in cs:
        if not math.isfinite(value) or value < 0.0:
            return dict(_ALL_ZERO_SPLIT)
    for value in edges:
        if not math.isfinite(value):
            return dict(_ALL_ZERO_SPLIT)
    for i in range(n_bins):
        if not edges[i] < edges[i + 1]:
            return dict(_ALL_ZERO_SPLIT)

    total = math.fsum(cs)
    if not (total > 0.0):
        return dict(_ALL_ZERO_SPLIT)

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]

    # prefix sums of counts and of count * centre (for stable class means)
    pre_n = [0.0] * (n_bins + 1)
    pre_x = [0.0] * (n_bins + 1)
    pos_pre = [0] * (n_bins + 1)
    for i in range(n_bins):
        c = cs[i]
        pre_n[i + 1] = pre_n[i] + c
        pre_x[i + 1] = pre_x[i] + c * centres[i]
        pos_pre[i + 1] = pos_pre[i] + (1 if c > 0.0 else 0)

    candidates = []
    for s in range(n_bins - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue
        k = s + 1  # bins 0..s form class 0
        n0 = pre_n[k]
        n1 = total - n0
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue
        # a class is degenerate exactly when fewer than two bins carry mass
        if pos_pre[k] < 2 or (pos_pre[n_bins] - pos_pre[k]) < 2:
            continue
        mu0 = pre_x[k] / n0
        mu1 = (pre_x[n_bins] - pre_x[k]) / n1
        var0 = math.fsum(cs[i] * (centres[i] - mu0) ** 2 for i in range(k)) / n0
        var1 = math.fsum(cs[i] * (centres[i] - mu1) ** 2 for i in range(k, n_bins)) / n1
        if not (var0 > 0.0) or not (var1 > 0.0):
            continue
        sd0 = math.sqrt(var0)
        sd1 = math.sqrt(var1)
        p0 = n0 / total
        p1 = n1 / total
        criterion = (1.0
                     + 2.0 * (p0 * math.log(sd0) + p1 * math.log(sd1))
                     - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(criterion):
            continue
        candidates.append((s, boundary, criterion))

    if not candidates:
        return dict(_ALL_ZERO_SPLIT)

    best = min(entry[2] for entry in candidates)
    chosen = None
    for entry in candidates:  # ascending s
        if entry[2] <= best + 1e-12:
            chosen = entry
            break
    if chosen is None:  # pragma: no cover - defensive
        return dict(_ALL_ZERO_SPLIT)
    return {
        "status": "OK",
        "split_index": int(chosen[0]),
        "threshold": float(chosen[1]),
        "criterion": float(chosen[2]),
    }


def histogram_edges(cfg):
    hist = cfg["histogram"]
    low = float(hist["min"])
    high = float(hist["max"])
    bins = int(hist["bins"])
    step = (high - low) / bins
    return [low + i * step for i in range(bins + 1)]


def parse_histogram(raw, cfg):
    """Convert an EE fixedHistogram result into a dense list of ``bins`` counts."""
    hist = cfg["histogram"]
    low = float(hist["min"])
    high = float(hist["max"])
    bins = int(hist["bins"])
    span = high - low
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram result")
    if len(raw) == 0:
        return counts
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram entry")
        left, count = item[0], item[1]
        if left is None or count is None:
            raise ValueError("malformed histogram entry")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram entry")
        index = int(round((left - low) * bins / span))
        if index < 0 or index >= bins or index in seen:
            raise ValueError("malformed histogram entry")
        seen.add(index)
        rounded = int(round(count))
        counts[index] = rounded if abs(count - rounded) < 1e-9 else count
    return counts


def window_rectangle(cfg):
    transform = [float(v) for v in cfg["window_transform"]]
    a, _b, c, _d, e, f = transform
    width = float(cfg["width"])
    height = float(cfg["height"])
    x0, y0 = c, f
    x1 = c + width * a
    y1 = f + height * e
    return ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def window_histogram(image, cfg, geometry):
    hist = cfg["histogram"]
    reducer = ee.Reducer.fixedHistogram(
        float(hist["min"]), float(hist["max"]), int(hist["bins"]), False
    ).unweighted()
    info = image.reduceRegion(reducer=reducer, **reduction_args(cfg, geometry)).getInfo()
    if info is None:
        raw = None
    elif isinstance(info, dict):
        raw = info.get("VV")
    else:
        raise ValueError("malformed reduceRegion result")
    return parse_histogram(raw, cfg)


def empty_image():
    return ee.Image.constant(0).toDouble().updateMask(ee.Image.constant(0))


def main():
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    geometry = window_rectangle(cfg)
    edges = histogram_edges(cfg)
    threshold_range = cfg.get("threshold_range", [-30, -5])

    dates = {}
    water = {}
    for date in ("pre", "post"):
        scene = ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        counts = window_histogram(scene, cfg, geometry)
        split = kittler_split(counts, edges, threshold_range)
        dates[date] = {
            "status": split["status"],
            "split_index": split["split_index"],
            "threshold": split["threshold"],
            "criterion": split["criterion"],
            "histogram_counts": counts,
        }
        if split["status"] == "OK":
            water[date] = scene.lt(float(split["threshold"]))
        else:
            water[date] = empty_image()

    wc_known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0))
    obs_known = waterclass.mask().Not().And(valid_obs.gt(0).unmask(0))
    known = wc_known.Or(obs_known).unmask(0)
    permanent = waterclass.eq(3).unmask(0)

    flood = (water["post"]
             .And(water["pre"].Not())
             .And(permanent.Not())
             .updateMask(known))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    ok = (all(dates[date]["status"] == "OK" for date in ("pre", "post"))
          and all(receipt.get("status") == "completed" for receipt in outputs.values()))

    result = {
        "task_id": cfg["task_id"],
        "status": "OK" if ok else "NO_VALID_SPLIT",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    print("L2_DONE", cfg["task_id"], result["status"])


if __name__ == "__main__":
    main()
