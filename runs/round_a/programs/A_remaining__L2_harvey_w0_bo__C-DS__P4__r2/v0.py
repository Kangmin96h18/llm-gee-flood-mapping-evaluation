import json
import math


def _finite_edges(edges):
    if not isinstance(edges, (list, tuple)) or len(edges) < 2:
        raise ValueError("bin_edges must contain at least two edges")
    vals = []
    for e in edges:
        v = float(e)
        if not math.isfinite(v):
            raise ValueError("non-finite bin edge")
        vals.append(v)
    for a, b in zip(vals, vals[1:]):
        if not (b > a):
            raise ValueError("bin edges must be strictly increasing")
    return vals


def _tile_counts(counts, n_bins):
    if not isinstance(counts, (list, tuple)) or len(counts) != n_bins:
        raise ValueError("tile counts must have one value per bin")
    out = []
    for c in counts:
        v = float(c)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("tile counts must be finite and nonnegative")
        out.append(v)
    return out


def _as_int(value, name):
    if isinstance(value, bool):
        raise ValueError(name + " must be an integer")
    try:
        f = float(value)
    except Exception:
        raise ValueError(name + " must be an integer")
    if not math.isfinite(f) or f != int(f):
        raise ValueError(name + " must be an integer")
    return int(f)


def _etas_for_counts(counts, centers, candidates):
    total = 0.0
    weighted_sum = 0.0
    positive_bins = 0
    for c, x in zip(counts, centers):
        total += c
        weighted_sum += c * x
        if c > 0.0:
            positive_bins += 1
    if total <= 0.0:
        return None
    if positive_bins < 2:
        return None
    mean_t = weighted_sum / total
    var_t = 0.0
    for c, x in zip(counts, centers):
        d = x - mean_t
        var_t += c * d * d
    var_t /= total
    if not math.isfinite(var_t) or var_t <= 0.0:
        return None

    prefix_c = [0.0]
    prefix_w = [0.0]
    for c, x in zip(counts, centers):
        prefix_c.append(prefix_c[-1] + c)
        prefix_w.append(prefix_w[-1] + c * x)

    etas = {}
    n_bins = len(counts)
    for s in candidates:
        if s < 0 or s > n_bins - 2:
            continue
        c0 = prefix_c[s + 1]
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        m0 = prefix_w[s + 1] / c0
        m1 = (weighted_sum - prefix_w[s + 1]) / c1
        eta = (c0 / total) * (c1 / total) * ((m0 - m1) ** 2) / var_t
        if math.isfinite(eta):
            etas[s] = eta
    return etas


def bmax_otsu(payload):
    """Pure Bmax/Otsu calculation for one date.

    The function performs no Earth Engine calls and no I/O.  It returns the
    status, per-tile Bmax values, selected tile indices, and the selected Otsu
    split on the pooled histogram of the selected tiles.
    """
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    edges = _finite_edges(payload["bin_edges"])
    tiles = payload["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")
    cutoff = float(payload["bmax_cutoff"])
    if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must lie strictly between 0 and 1")
    tr = payload["threshold_range"]
    if not isinstance(tr, (list, tuple)) or len(tr) != 2:
        raise ValueError("threshold_range must contain two values")
    lo = float(tr[0])
    hi = float(tr[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("invalid threshold_range")

    n_bins = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n_bins)]
    candidates = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    parsed_counts = []
    tile_valid = []
    tile_bmax = []

    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("each tile must be a dict")
        counts = _tile_counts(tile["counts"], n_bins)
        parsed_counts.append(counts)
        valid_pixels = _as_int(tile["valid_pixels"], "valid_pixels")
        tile_pixels = _as_int(tile["tile_pixels"], "tile_pixels")
        if tile_pixels <= 0:
            raise ValueError("tile_pixels must be positive")
        if valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("valid_pixels must lie in [0, tile_pixels]")
        tile_valid.append(valid_pixels)

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = _etas_for_counts(counts, centers, candidates)
        if not etas:
            tile_bmax.append(None)
        else:
            tile_bmax.append(float(max(etas.values())))

    selected = []
    for idx, bmax in enumerate(tile_bmax):
        if bmax is not None and bmax > cutoff:
            selected.append(idx)

    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [0.0] * n_bins
    for idx in selected:
        counts = parsed_counts[idx]
        for k in range(n_bins):
            pooled[k] += counts[k]

    pooled_etas = _etas_for_counts(pooled, centers, candidates)
    if not pooled_etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(pooled_etas.values())
    target = eta_max - 1e-12
    chosen = None
    for s in candidates:
        if s in pooled_etas and pooled_etas[s] >= target:
            chosen = s
            break
    if chosen is None:
        chosen = max(pooled_etas, key=lambda s: pooled_etas[s])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": int(chosen),
        "threshold": float(edges[chosen + 1]),
        "criterion": float(pooled_etas[chosen]),
    }


def _parse_hist_result(result, n_bins):
    """Return (counts, valid_pixel_count) from a reduceRegion result."""
    zero = [0] * n_bins
    if not isinstance(result, dict) or not result:
        return zero, 0

    hist_key = None
    count_key = None
    for key in result:
        if key.endswith("_histogram") and hist_key is None:
            hist_key = key
        if key.endswith("_count") and count_key is None:
            count_key = key

    raw = result.get(hist_key) if hist_key is not None else None
    if raw is None or raw == []:
        counts = zero
    else:
        if not isinstance(raw, (list, tuple)) or len(raw) != n_bins:
            raise ValueError("malformed histogram result")
        counts = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise ValueError("malformed histogram bucket")
            c = item[1]
            if c is None:
                c = 0
            if isinstance(c, bool):
                raise ValueError("malformed histogram count")
            cf = float(c)
            if not math.isfinite(cf) or cf < 0.0:
                raise ValueError("malformed histogram count")
            counts.append(int(cf) if cf == int(cf) else cf)

    valid = result.get(count_key) if count_key is not None else 0
    if valid is None:
        valid = 0
    valid = _as_int(valid, "valid pixel count")
    if valid < 0:
        raise ValueError("negative valid pixel count")
    return counts, valid


def _plain_count(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    f = float(value)
    if not math.isfinite(f):
        return 0
    r = round(f)
    if abs(f - r) <= 1e-9:
        return int(r)
    return f


def _receipt_complete(receipt):
    if receipt is None:
        return False
    if isinstance(receipt, dict):
        if "error" in receipt and receipt.get("error"):
            return False
        for key in ("status", "state", "result", "outcome"):
            if key in receipt:
                v = receipt[key]
                if isinstance(v, bool):
                    return v
                if v is None:
                    return False
                if isinstance(v, str):
                    return v.strip().upper() in {
                        "OK", "COMPLETE", "COMPLETED", "SUCCESS",
                        "SUCCEEDED", "DONE", "FINISHED",
                    }
                break
    return True


def main():
    import ee
    import runner_io_main

    # The helper initializes the project and returns the three supplied images.
    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs.get("county_mask")
        jrc_waterclass = inputs.get("jrc_waterclass")
        jrc_valid_obs = inputs.get("jrc_valid_obs")
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    crs = task["crs"]
    transform = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task.get("tile_size", 512))
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = float(task.get("tile_scale", 4))
    bmax_cutoff = float(task.get("bmax_cutoff", 0.65))
    threshold_range = [float(task["threshold_range"][0]),
                       float(task["threshold_range"][1])]
    county_band = task.get("county_asset_band", "b1")

    hist_cfg = task["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    n_bins = int(hist_cfg["bins"])
    bin_step = (hist_max - hist_min) / float(n_bins)
    bin_edges = [hist_min + i * bin_step for i in range(n_bins + 1)]

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    crs_projection = ee.Projection(crs)

    county_img = county_mask.select(county_band).reproject(
        crs=crs, crsTransform=transform
    )
    county_bool = county_img.mask().unmask(0)

    def prepare_vv(image_id):
        raw = ee.Image(image_id).select("VV")
        reprojected = raw.reproject(crs=crs, crsTransform=transform)
        observation_mask = reprojected.mask().unmask(0)
        combined_mask = observation_mask.And(county_bool)
        return reprojected.updateMask(combined_mask), combined_mask

    pre_img, pre_mask = prepare_vv(pre_id)
    post_img, post_mask = prepare_vv(post_id)

    # JRC masks are needed only for the flood classification.
    wc = jrc_waterclass.select("waterClass").reproject(
        crs=crs, crsTransform=transform
    )
    valid_obs = jrc_valid_obs.select("valid_obs").reproject(
        crs=crs, crsTransform=transform
    )
    wc_unmasked = wc.unmask(-1)
    valid_unmasked = valid_obs.unmask(0)
    known_bool = (
        wc_unmasked.gte(1).And(wc_unmasked.lte(3))
        .Or(wc_unmasked.eq(-1).And(valid_unmasked.gt(0)))
    )
    permanent_bool = wc_unmasked.eq(3)

    x_origin = transform[2]
    y_origin = transform[5]
    x_step = transform[0]
    y_step = transform[4]
    tile_pixels = tile_size * tile_size

    n_rows = height // tile_size
    n_cols = width // tile_size

    tile_geometries = []
    for i in range(n_rows):
        for j in range(n_cols):
            x_a = x_origin + j * tile_size * x_step
            x_b = x_origin + (j + 1) * tile_size * x_step
            y_a = y_origin + i * tile_size * y_step
            y_b = y_origin + (i + 1) * tile_size * y_step
            xmin, xmax = sorted((x_a, x_b))
            ymin, ymax = sorted((y_a, y_b))
            rect = ee.Geometry.Rectangle(
                [[xmin, ymin], [xmax, ymax]],
                proj=crs_projection,
                geodesic=False,
            )
            tile_geometries.append(rect)

    reducer = (
        ee.Reducer.fixedHistogram(hist_min, hist_max, n_bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    def reduce_tile(image, geometry):
        result = image.reduceRegion(
            reducer=reducer,
            geometry=geometry,
            crs=crs,
            crsTransform=transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        ).getInfo()
        return _parse_hist_result(result, n_bins)

    def compute_date(image):
        tile_payload = []
        tile_valid_pixels = []
        for geometry in tile_geometries:
            counts, valid_pixels = reduce_tile(image, geometry)
            tile_payload.append({
                "counts": counts,
                "valid_pixels": valid_pixels,
                "tile_pixels": tile_pixels,
            })
            tile_valid_pixels.append(int(valid_pixels))

        output = bmax_otsu({
            "bin_edges": bin_edges,
            "tiles": tile_payload,
            "bmax_cutoff": bmax_cutoff,
            "threshold_range": threshold_range,
        })

        pooled = [0] * n_bins
        for idx in output["selected_tiles"]:
            tile_counts = tile_payload[idx]["counts"]
            for k in range(n_bins):
                pooled[k] += tile_counts[k]
        pooled = [_plain_count(v) for v in pooled]

        return output, tile_valid_pixels, pooled

    pre_output, pre_tile_valid, pre_pooled = compute_date(pre_img)
    post_output, post_tile_valid, post_pooled = compute_date(post_img)

    def empty_masked():
        return (
            ee.Image.constant(0)
            .reproject(crs=crs, crsTransform=transform)
            .updateMask(ee.Image.constant(0))
        )

    pre_ok = pre_output["status"] == "OK" and pre_output["threshold"] is not None
    post_ok = post_output["status"] == "OK" and post_output["threshold"] is not None

    if pre_ok:
        pre_water_img = pre_img.lt(float(pre_output["threshold"]))
    else:
        pre_water_img = empty_masked()

    if post_ok:
        post_water_img = post_img.lt(float(post_output["threshold"]))
    else:
        post_water_img = empty_masked()

    if pre_ok and post_ok:
        pre_water_bool = pre_water_img.unmask(0)
        post_water_bool = post_water_img.unmask(0)
        flood_bool = (
            post_water_bool
            .And(pre_water_bool.Not())
            .And(permanent_bool.Not())
        )
        flood_domain = pre_mask.And(post_mask).And(known_bool)
        flood_img = flood_bool.updateMask(flood_domain)
    else:
        flood_img = empty_masked()

    outputs = {}
    for name, image in (
        ("pre_water", pre_water_img),
        ("post_water", post_water_img),
        ("flood", flood_img),
    ):
        try:
            outputs[name] = runner_io_main.save_raster(image, name)
        except Exception:
            outputs[name] = None

    all_exports_complete = all(
        _receipt_complete(outputs.get(name))
        for name in ("pre_water", "post_water", "flood")
    )
    top_status = "OK" if (pre_ok and post_ok and all_exports_complete) else "NO_BIMODAL_TILE"

    pre_result = {
        "status": pre_output["status"],
        "tile_valid_pixels": [int(v) for v in pre_tile_valid],
        "tile_bmax": [None if v is None else float(v) for v in pre_output["tile_bmax"]],
        "selected_tiles": [int(i) for i in pre_output["selected_tiles"]],
        "split_index": (None if pre_output["split_index"] is None
                        else int(pre_output["split_index"])),
        "threshold": (None if pre_output["threshold"] is None
                      else float(pre_output["threshold"])),
        "criterion": (None if pre_output["criterion"] is None
                      else float(pre_output["criterion"])),
        "pooled_histogram_counts": pre_pooled,
    }

    post_result = {
        "status": post_output["status"],
        "tile_valid_pixels": [int(v) for v in post_tile_valid],
        "tile_bmax": [None if v is None else float(v) for v in post_output["tile_bmax"]],
        "selected_tiles": [int(i) for i in post_output["selected_tiles"]],
        "split_index": (None if post_output["split_index"] is None
                        else int(post_output["split_index"])),
        "threshold": (None if post_output["threshold"] is None
                      else float(post_output["threshold"])),
        "criterion": (None if post_output["criterion"] is None
                      else float(post_output["criterion"])),
        "pooled_histogram_counts": post_pooled,
    }

    result = {
        "status": top_status,
        "pre": pre_result,
        "post": post_result,
        "outputs": {
            "pre_water": outputs.get("pre_water"),
            "post_water": outputs.get("post_water"),
            "flood": outputs.get("flood"),
        },
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
