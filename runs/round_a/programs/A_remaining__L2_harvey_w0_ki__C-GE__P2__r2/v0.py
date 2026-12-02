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
    if b_len < 2 or total <= 0:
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
        if edge < lo or edge > hi:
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


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": 100000000,
        "tileScale": 4,
        "bestEffort": False,
    }


def _parse_histogram(raw):
    counts = [0] * 256
    if raw is None or raw == []:
        return counts
    if not isinstance(raw, list) or len(raw) != 256:
        raise ValueError("Malformed non-empty histogram returned from GEE")
    for i, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = entry
        idx = int(round((float(left) + 40.0) * 256.0 / 50.0))
        if idx != i or idx < 0 or idx >= 256:
            raise ValueError("Unexpected histogram bin edge alignment")
        counts[idx] = int(round(float(count)))
    return counts


def _analyse_date(image, cfg, geom):
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **_reduction_args(cfg, geom)).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = _parse_histogram(raw)
    edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
    split_res = kittler_split(counts, edges, cfg["threshold_range"])

    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(float(split_res["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_record = {
        "status": split_res["status"],
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_record, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    geom = _window_region(cfg)

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg, geom)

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
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
        and all(r.get("status") == "completed" for r in outputs.values())
    )

    result = {
        "task_id": cfg["task_id"],
        "status": "OK" if all_ok else "NO_VALID_SPLIT",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
