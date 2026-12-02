import json
import math
from pathlib import Path
import numpy as np
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_arr = np.asarray(counts, dtype=np.float64)
    edges_arr = np.asarray(bin_edges, dtype=np.float64)

    if counts_arr.ndim != 1 or edges_arr.ndim != 1:
        raise ValueError("counts and bin_edges must be 1D")
    B = len(counts_arr)
    if B < 1 or len(edges_arr) != B + 1:
        raise ValueError("Invalid lengths for counts and bin_edges")
    if not (np.all(np.isfinite(counts_arr)) and np.all(counts_arr >= 0)):
        raise ValueError("counts must be finite and nonnegative")
    if not (np.all(np.isfinite(edges_arr)) and np.all(np.diff(edges_arr) > 0)):
        raise ValueError("bin_edges must be finite and strictly increasing")
    if threshold_range is None or len(threshold_range) != 2:
        raise ValueError("threshold_range must be a 2-element sequence")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range bounds must be finite with lo <= hi")

    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    if B < 2:
        return no_split

    total = float(np.sum(counts_arr))
    if total <= 0.0:
        return no_split

    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])
    pos = counts_arr > 0.0

    valid_splits = []
    for s in range(B - 1):
        thresh = float(edges_arr[s + 1])
        if thresh < lo or thresh > hi:
            continue

        # A class has zero (non-positive) variance iff fewer than two of its bins have a positive count
        if int(np.sum(pos[: s + 1])) < 2 or int(np.sum(pos[s + 1 :])) < 2:
            continue

        c0 = counts_arr[: s + 1]
        x0 = centers[: s + 1]
        c1 = counts_arr[s + 1 :]
        x1 = centers[s + 1 :]

        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = float(np.sum(c0 * x0)) / w0
        mu1 = float(np.sum(c1 * x1)) / w1

        var0 = float(np.sum(c0 * ((x0 - mu0) ** 2))) / w0
        var1 = float(np.sum(c1 * ((x1 - mu1) ** 2))) / w1
        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(J):
            valid_splits.append((int(s), thresh, float(J)))

    if not valid_splits:
        return no_split

    j_min = min(item[2] for item in valid_splits)
    for s, thresh, J in valid_splits:
        if J <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(thresh),
                "criterion": float(J),
            }

    return no_split


def _window_rectangle(cfg):
    tr = cfg["window_transform"]
    w = cfg["width"]
    h = cfg["height"]
    left = float(tr[2])
    top = float(tr[5])
    right = left + w * float(tr[0])
    bottom = top + h * float(tr[4])
    x_min, x_max = min(left, right), max(left, right)
    y_min, y_max = min(bottom, top), max(bottom, top)
    return ee.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _extract_histogram_counts(image, cfg, geom):
    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    n_bins = int(hist_cfg["bins"])

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        geometry=geom,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=int(cfg["max_pixels"]),
        tileScale=int(cfg["tile_scale"]),
        bestEffort=False,
    ).getInfo()

    raw = None if info is None else info.get("VV")
    counts = [0] * n_bins
    if raw is None or raw == []:
        return counts

    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result: not a list")

    step = (h_max - h_min) / n_bins
    seen = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, cnt = entry
        idx_float = (float(left) - h_min) / step
        idx = int(round(idx_float))
        if abs(idx_float - idx) > 1e-6 or idx < 0 or idx >= n_bins:
            raise ValueError(f"Malformed histogram bin edge: {left}")
        if idx in seen:
            raise ValueError(f"Duplicate histogram bin index: {idx}")
        seen.add(idx)
        if cnt is None or float(cnt) < 0 or not math.isfinite(float(cnt)):
            raise ValueError(f"Invalid histogram count: {cnt}")
        counts[idx] = int(round(float(cnt)))

    return counts


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    geom = _window_rectangle(cfg)
    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    n_bins = int(hist_cfg["bins"])
    edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]
    t_range = cfg["threshold_range"]

    images = {}
    dates = {}
    water = {}

    for date in ("pre", "post"):
        img = ee.Image(cfg[f"{date}_id"]).select("VV").updateMask(county)
        images[date] = img
        counts = _extract_histogram_counts(img, cfg, geom)
        split_res = kittler_split(counts, edges, t_range)

        dates[date] = {
            "status": split_res["status"],
            "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
            "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
            "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
            "histogram_counts": [int(c) for c in counts],
        }

        if split_res["status"] == "OK":
            water[date] = img.lt(float(split_res["threshold"]))
        else:
            water[date] = ee.Image(0).updateMask(ee.Image(0)).rename("VV")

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

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_exports_ok = all(
        outputs[k].get("status") == "completed" for k in ("pre_water", "post_water", "flood")
    )
    both_dates_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    top_status = "OK" if (both_dates_ok and all_exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
