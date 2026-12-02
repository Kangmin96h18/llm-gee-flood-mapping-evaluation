import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split. No GEE, no I/O."""
    B = len(counts)
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if B < 1 or len(bin_edges) != B + 1:
        return dict(no_result)

    total = 0.0
    for c in counts:
        total += float(c)
    if total <= 0.0:
        return dict(no_result)

    centers = [(float(bin_edges[i]) + float(bin_edges[i + 1])) / 2.0 for i in range(B)]

    candidates = []
    for s in range(0, B - 1):
        boundary = float(bin_edges[s + 1])
        if not (lo <= boundary <= hi):
            continue

        n0 = 0.0
        sx0 = 0.0
        k0 = 0
        for i in range(0, s + 1):
            c = float(counts[i])
            x = centers[i]
            if c > 0.0:
                k0 += 1
            n0 += c
            sx0 += c * x

        n1 = 0.0
        sx1 = 0.0
        k1 = 0
        for i in range(s + 1, B):
            c = float(counts[i])
            x = centers[i]
            if c > 0.0:
                k1 += 1
            n1 += c
            sx1 += c * x

        if n0 <= 0.0 or n1 <= 0.0 or k0 < 2 or k1 < 2:
            continue

        m0 = sx0 / n0
        m1 = sx1 / n1

        v0 = 0.0
        for i in range(0, s + 1):
            c = float(counts[i])
            d = centers[i] - m0
            v0 += c * d * d
        v0 /= n0

        v1 = 0.0
        for i in range(s + 1, B):
            c = float(counts[i])
            d = centers[i] - m1
            v1 += c * d * d
        v1 /= n1

        if v0 <= 0.0 or v1 <= 0.0:
            continue

        P0 = n0 / total
        P1 = n1 / total

        J = (
            1.0
            + 2.0 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1)))
            - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
        )
        if not math.isfinite(J):
            continue
        candidates.append((s, J))

    if not candidates:
        return dict(no_result)

    jmin = min(j for _, j in candidates)
    for s, j in candidates:
        if j <= jmin + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(bin_edges[s + 1]),
                "criterion": float(j),
            }
    return dict(no_result)


def main():
    import ee
    import runner_io_s24 as rio

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    # Frozen affine window rectangle.
    tr = [float(v) for v in task["window_transform"]]
    a, b, c, d, e, f = tr
    width = int(task["width"])
    height = int(task["height"])
    xs = [c, c + width * a]
    ys = [f, f + height * e]
    coords = [min(xs), min(ys), max(xs), max(ys)]
    geom = ee.Geometry.Rectangle(
        coords, proj=ee.Projection(task["crs"]), geodesic=False
    )

    hist_min = float(task["histogram"]["min"])
    hist_max = float(task["histogram"]["max"])
    nbins = int(task["histogram"]["bins"])
    edges = [hist_min + i * (hist_max - hist_min) / nbins for i in range(nbins + 1)]
    span = hist_max - hist_min

    def reduce_hist(image):
        info = image.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(hist_min, hist_max, nbins, False).unweighted(),
            geometry=geom,
            crs=task["crs"],
            crsTransform=task["window_transform"],
            maxPixels=task["max_pixels"],
            tileScale=task["tile_scale"],
            bestEffort=False,
        ).getInfo()

        raw = None
        if isinstance(info, dict):
            raw = info.get("VV")

        counts = [0.0] * nbins
        if raw is None:
            return counts
        if not isinstance(raw, list):
            raise ValueError("malformed histogram result")
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("malformed histogram entry")
            left = float(entry[0])
            count = float(entry[1])
            if not (math.isfinite(left) and math.isfinite(count)):
                raise ValueError("malformed histogram entry")
            idx = int(round((left - hist_min) * nbins / span))
            if 0 <= idx < nbins:
                counts[idx] = count
        return counts

    def load_vv(image_id):
        return ee.Image(image_id).select("VV").toDouble().updateMask(county)

    def masked_empty():
        return ee.Image(0).updateMask(ee.Image(0))

    threshold_range = task["threshold_range"]

    dates = {}
    vv_imgs = {}
    counts_by_date = {}
    for key in ("pre", "post"):
        vv = load_vv(task[key + "_id"])
        vv_imgs[key] = vv
        counts = reduce_hist(vv)
        counts_by_date[key] = counts
        dates[key] = kittler_split(counts, edges, threshold_range)

    # Water masks: VV < threshold, defined exactly where county & VV are valid.
    water = {}
    for key in ("pre", "post"):
        split = dates[key]
        if split["status"] == "OK":
            water[key] = vv_imgs[key].lt(float(split["threshold"]))
        else:
            water[key] = masked_empty()

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    known_explicit = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))
    known_masked = wc.mask().Not().And(obs.gt(0))
    known = known_explicit.unmask(0).Or(known_masked.unmask(0)).gt(0)
    permanent = wc.eq(3).unmask(0)

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    if both_ok:
        flood_val = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
        )
        flood_mask = (
            county.unmask(0).gt(0)
            .And(vv_imgs["pre"].mask().gt(0))
            .And(vv_imgs["post"].mask().gt(0))
            .And(known)
        )
        flood = flood_val.unmask(0).updateMask(flood_mask)
    else:
        flood = masked_empty()

    receipts = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    def date_result(key):
        split = dates[key]
        counts = [int(round(float(c))) for c in counts_by_date[key]]
        if split["status"] == "OK":
            return {
                "status": "OK",
                "split_index": int(split["split_index"]),
                "threshold": float(split["threshold"]),
                "criterion": float(split["criterion"]),
                "histogram_counts": counts,
            }
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
            "histogram_counts": counts,
        }

    exports_completed = all(
        isinstance(r, dict) and r.get("status") == "completed" for r in receipts.values()
    )
    top_ok = both_ok and exports_completed

    result = {
        "task_id": task["task_id"],
        "status": "OK" if top_ok else "NO_VALID_SPLIT",
        "pre": date_result("pre"),
        "post": date_result("post"),
        "outputs": receipts,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
