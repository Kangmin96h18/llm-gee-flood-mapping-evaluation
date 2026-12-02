import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b_len = len(counts_list)
    if b_len < 1 or len(edges_list) != b_len + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    total = sum(counts_list)
    if total <= 0 or b_len < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [(edges_list[i] + edges_list[i + 1]) * 0.5 for i in range(b_len)]

    candidates = []
    for s in range(b_len - 1):
        edge = edges_list[s + 1]
        if not (lo <= edge <= hi):
            continue

        c0 = counts_list[: s + 1]
        c1 = counts_list[s + 1 :]

        pos0 = sum(1 for c in c0 if c > 0)
        pos1 = sum(1 for c in c1 if c > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = sum(c0)
        w1 = sum(c1)
        if w0 <= 0 or w1 <= 0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        x0 = centers[: s + 1]
        x1 = centers[s + 1 :]

        mu0 = sum(c * x for c, x in zip(c0, x0)) / w0
        mu1 = sum(c * x for c, x in zip(c1, x1)) / w1

        var0 = sum(c * (x - mu0) ** 2 for c, x in zip(c0, x0)) / w0
        var1 = sum(c * (x - mu1) ** 2 for c, x in zip(c1, x1)) / w1
        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            candidates.append((s, edge, j_val))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    for s, edge, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edge),
                "criterion": float(j_val),
            }

    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _window_region(cfg):
    tr = cfg["window_transform"]
    w = cfg["width"]
    h = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _extract_histogram(raw, hist_min=-40.0, hist_max=10.0, n_bins=256):
    if raw is None:
        return [0] * n_bins
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result")
    if len(raw) == 0:
        return [0] * n_bins
    counts = [0] * n_bins
    step = (hist_max - hist_min) / n_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = item
        idx = int(round((float(left) - hist_min) / step))
        if idx < 0 or idx >= n_bins or abs((hist_min + idx * step) - float(left)) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("Duplicate histogram bin")
        seen.add(idx)
        c_int = int(round(float(count)))
        if c_int < 0 or abs(float(count) - c_int) > 1e-6:
            raise ValueError("Invalid histogram count")
        counts[idx] = c_int
    return counts


def _analyse_date(image, cfg, geom):
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        geometry=geom,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False,
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = _extract_histogram(raw, -40.0, 10.0, 256)
    edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
    split_res = kittler_split(counts, edges, cfg["threshold_range"])
    date_out = {
        "status": split_res["status"],
        "split_index": split_res["split_index"],
        "threshold": split_res["threshold"],
        "criterion": split_res["criterion"],
        "histogram_counts": counts,
    }
    if split_res["status"] == "OK":
        water = image.lt(split_res["threshold"])
    else:
        water = ee.Image(0).updateMask(ee.Image(0))
    return date_out, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    geom = _window_region(cfg)

    pre_img = ee.Image(cfg["pre_id"]).select("VV").updateMask(county)
    post_img = ee.Image(cfg["post_id"]).select("VV").updateMask(county)

    pre_res, pre_water = _analyse_date(pre_img, cfg, geom)
    post_res, post_water = _analyse_date(post_img, cfg, geom)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if pre_res["status"] == "OK" and post_res["status"] == "OK":
        flood = (
            post_water.And(pre_water.Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(pre_water, "pre_water"),
        "post_water": rio.save_raster(post_water, "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_ok = pre_res["status"] == "OK" and post_res["status"] == "OK"
    all_completed = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    top_status = "OK" if (both_ok and all_completed) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": pre_res,
        "post": post_res,
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
