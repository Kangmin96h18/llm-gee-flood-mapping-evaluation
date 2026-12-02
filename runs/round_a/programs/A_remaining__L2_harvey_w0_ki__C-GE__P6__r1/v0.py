import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b_count = len(counts_list)
    if b_count < 1 or len(edges_list) != b_count + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and not (e > edges_list[i - 1]):
            raise ValueError("Bin edges must be strictly increasing")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    total = sum(counts_list)
    if b_count < 2 or total <= 0.0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b_count)]
    candidates = []

    for s in range(b_count - 1):
        boundary = edges_list[s + 1]
        if not (lo <= boundary <= hi):
            continue

        c0 = counts_list[: s + 1]
        c1 = counts_list[s + 1 :]

        pos0 = sum(1 for c in c0 if c > 0.0)
        pos1 = sum(1 for c in c1 if c > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = sum(c0)
        w1 = sum(c1)
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = sum(c0[i] * centres[i] for i in range(s + 1)) / w0
        mu1 = sum(c1[i] * centres[s + 1 + i] for i in range(b_count - 1 - s)) / w1

        var0 = sum(c0[i] * ((centres[i] - mu0) ** 2) for i in range(s + 1)) / w0
        var1 = sum(c1[i] * ((centres[s + 1 + i] - mu1) ** 2) for i in range(b_count - 1 - s)) / w1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            candidates.append((int(s), float(boundary), float(j_val)))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    for s, boundary, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(j_val),
            }

    s, boundary, j_val = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(boundary),
        "criterion": float(j_val),
    }


def region(cfg):
    tr = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def parse_histogram(raw, h_min=-40.0, h_max=10.0, n_bins=256):
    if raw is None or raw == []:
        return [0] * n_bins
    if not isinstance(raw, list) or len(raw) != n_bins:
        raise ValueError("Malformed non-empty histogram")
    counts = [0] * n_bins
    step = (h_max - h_min) / n_bins
    for i, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = item
        expected_left = h_min + i * step
        if abs(float(left) - expected_left) > 1e-6:
            idx = int(round((float(left) - h_min) * n_bins / (h_max - h_min)))
            if idx < 0 or idx >= n_bins:
                raise ValueError("Histogram bin index out of range")
        else:
            idx = i
        c_val = int(round(float(count)))
        if c_val < 0:
            raise ValueError("Negative histogram count")
        counts[idx] = c_val
    return counts


def analyse_date(image, cfg):
    h_cfg = cfg.get("histogram", {})
    h_min = float(h_cfg.get("min", -40))
    h_max = float(h_cfg.get("max", 10))
    n_bins = int(h_cfg.get("bins", 256))
    t_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
    raw = image.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg))).getInfo().get("VV")
    counts = parse_histogram(raw, h_min, h_max, n_bins)
    edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]
    split_res = kittler_split(counts, edges, t_range)

    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(float(split_res["threshold"]))
    else:
        water = ee.Image(0).updateMask(ee.Image(0))

    date_info = {
        "status": split_res["status"],
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_info, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse_date(images[date], cfg)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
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
            .updateMask(county)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    exports_ok = all(r.get("status") == "completed" for r in outputs.values())
    top_status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
