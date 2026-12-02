import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth threshold selection. No GEE, no I/O."""
    B = len(counts)
    lo, hi = threshold_range

    if B < 1 or len(bin_edges) != B + 1:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    total = sum(counts)
    if total <= 0:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    candidates = {}
    for s in range(B - 1):
        edge_val = bin_edges[s + 1]
        if edge_val < lo or edge_val > hi:
            continue

        sum0 = sum(counts[:s + 1])
        sum1 = sum(counts[s + 1:])
        if sum0 <= 0 or sum1 <= 0:
            continue

        pos0 = sum(1 for c in counts[:s + 1] if c > 0)
        pos1 = sum(1 for c in counts[s + 1:] if c > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        P0 = sum0 / total
        P1 = sum1 / total

        mean0 = sum(counts[i] * centres[i] for i in range(s + 1)) / sum0
        mean1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / sum1

        var0 = sum(counts[i] * (centres[i] - mean0) ** 2 for i in range(s + 1)) / sum0
        var1 = sum(counts[i] * (centres[i] - mean1) ** 2 for i in range(s + 1, B)) / sum1

        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        candidates[s] = J

    if not candidates:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    J_min = min(candidates.values())

    best_s = None
    for s in sorted(candidates.keys()):
        if candidates[s] <= J_min + 1e-12:
            best_s = s
            break

    return {
        "status": "OK",
        "split_index": best_s,
        "threshold": bin_edges[best_s + 1],
        "criterion": candidates[best_s],
    }


def main():
    import ee
    import runner_io_s24 as rio

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    jrc_wc = inputs["jrc_waterclass"]
    jrc_obs = inputs["jrc_valid_obs"]

    # Window rectangle from frozen affine grid
    tr = task["window_transform"]
    w, h = task["width"], task["height"]
    left = tr[2]
    right = left + w * tr[0]
    top = tr[5]
    bottom = top + h * tr[4]
    rect = ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )

    # Load VV (already dB), preserve observation masks
    pre_img = ee.Image(task["pre_id"]).select("VV")
    post_img = ee.Image(task["post_id"]).select("VV")

    # Apply county mask for reductions and classification domain
    pre_masked = pre_img.updateMask(county)
    post_masked = post_img.updateMask(county)

    # Histogram reducer and reduction arguments
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    red_args = {
        "geometry": rect,
        "crs": task["crs"],
        "crsTransform": task["window_transform"],
        "maxPixels": task["max_pixels"],
        "tileScale": task["tile_scale"],
        "bestEffort": False,
    }

    pre_info = pre_masked.reduceRegion(reducer=reducer, **red_args).getInfo()
    post_info = post_masked.reduceRegion(reducer=reducer, **red_args).getInfo()
    pre_raw = (pre_info or {}).get("VV")
    post_raw = (post_info or {}).get("VV")

    # Parse histograms
    bin_edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]

    def parse_hist(raw):
        counts = [0] * 256
        if raw is None:
            return counts
        if isinstance(raw, list) and len(raw) == 0:
            return counts
        if not isinstance(raw, list):
            raise ValueError("malformed histogram result")
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("malformed histogram entry")
            left_edge = float(item[0])
            count = item[1]
            idx = int(round((left_edge + 40.0) * 256.0 / 50.0))
            if idx < 0 or idx >= 256:
                raise ValueError("histogram bin index out of range")
            counts[idx] = int(round(float(count)))
        return counts

    pre_counts = parse_hist(pre_raw)
    post_counts = parse_hist(post_raw)

    # Kittler split
    threshold_range = task["threshold_range"]
    pre_result = kittler_split(pre_counts, bin_edges, threshold_range)
    post_result = kittler_split(post_counts, bin_edges, threshold_range)

    # JRC known and permanent water
    in_123 = jrc_wc.eq(1).Or(jrc_wc.eq(2)).Or(jrc_wc.eq(3)).unmask(0)
    masked_and_obs = jrc_wc.mask().Not().And(jrc_obs.gt(0).unmask(0))
    known = in_123.Or(masked_and_obs)
    permanent = jrc_wc.eq(3).unmask(0)

    # Water images
    if pre_result["status"] == "OK":
        pre_water = pre_masked.lt(pre_result["threshold"])
    else:
        pre_water = ee.Image(0).updateMask(ee.Image(0))

    if post_result["status"] == "OK":
        post_water = post_masked.lt(post_result["threshold"])
    else:
        post_water = ee.Image(0).updateMask(ee.Image(0))

    # Flood
    both_ok = (pre_result["status"] == "OK") and (post_result["status"] == "OK")
    if both_ok:
        flood_val = post_water.And(pre_water.Not()).And(permanent.Not())
        flood = flood_val.updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    # Ensure single-band
    pre_water = pre_water.rename("water")
    post_water = post_water.rename("water")
    flood = flood.rename("water")

    # Export rasters
    outputs = {}
    outputs["pre_water"] = rio.save_raster(pre_water, "pre_water")
    outputs["post_water"] = rio.save_raster(post_water, "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

    # Build result.json
    def date_entry(result, counts):
        return {
            "status": result["status"],
            "split_index": result["split_index"],
            "threshold": result["threshold"],
            "criterion": result["criterion"],
            "histogram_counts": counts,
        }

    top_status = "OK" if both_ok else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status": top_status,
        "pre": date_entry(pre_result, pre_counts),
        "post": date_entry(post_result, post_counts),
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )
    print("DONE", task["task_id"], top_status)


if __name__ == "__main__":
    main()
