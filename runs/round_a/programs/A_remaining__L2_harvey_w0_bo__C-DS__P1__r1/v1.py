import json
import math


def _to_number(value):
    """Convert an integral float to int, otherwise return the float."""
    f = float(value)
    if math.isfinite(f) and abs(f - round(f)) < 1e-9:
        return int(round(f))
    return f


def _extract_value(res, preferred):
    if res is None:
        return None
    if isinstance(res, dict):
        if preferred in res:
            return res[preferred]
        if len(res) == 1:
            return next(iter(res.values()))
        for v in res.values():
            if v is not None:
                return v
        return None
    return res


def _parse_count(value):
    if value is None:
        return 0
    if isinstance(value, dict):
        if "count" in value:
            value = value["count"]
        elif len(value) == 1:
            value = next(iter(value.values()))
        else:
            raise ValueError("malformed count")
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("malformed count")
        value = value[0]
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError("malformed count")
    if not math.isfinite(f) or f < 0:
        raise ValueError("invalid count")
    return int(round(f))


def _parse_hist(value, edges):
    """Parse an Earth Engine fixedHistogram result into B plain counts."""
    B = len(edges) - 1
    step = edges[1] - edges[0]
    if value is None:
        return [0] * B
    if isinstance(value, dict):
        for key in ("histogram", "counts", "values"):
            if key in value:
                value = value[key]
                break
        else:
            if len(value) == 1:
                value = next(iter(value.values()))
            else:
                raise ValueError("malformed histogram dictionary")
    if not isinstance(value, (list, tuple)):
        raise ValueError("malformed histogram")
    if len(value) == 0:
        return [0] * B

    # Some contexts may return one number per bin.
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
        if len(value) == B:
            return [_to_number(float(x)) for x in value]
        if len(value) == 2 * B:
            out = [0.0] * B
            for i in range(B):
                bucket = float(value[2 * i])
                cnt = float(value[2 * i + 1])
                if not math.isfinite(cnt) or cnt < 0:
                    raise ValueError("invalid histogram count")
                idx = int(math.floor((bucket - edges[0]) / step + 0.5))
                idx = max(0, min(B - 1, idx))
                out[idx] += cnt
            return [_to_number(x) for x in out]
        raise ValueError("histogram length mismatch")

    first = value[0]
    last = value[-1]
    if not (isinstance(first, (list, tuple)) and len(first) == 2):
        raise ValueError("malformed histogram entry")

    def plausible(pos):
        try:
            a = float(first[pos])
            z = float(last[pos])
        except (TypeError, ValueError):
            return False
        lo_ok = edges[0] - step <= a <= edges[-1] + step
        hi_ok = edges[0] - step <= z <= edges[-1] + step
        return math.isfinite(a) and math.isfinite(z) and lo_ok and hi_ok and a <= z + 1e-9

    if plausible(0):
        bucket_pos, count_pos = 0, 1
    elif plausible(1):
        bucket_pos, count_pos = 1, 0
    else:
        raise ValueError("malformed histogram pairs")

    counts = [0.0] * B
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram pair")
        bucket = float(item[bucket_pos])
        cnt = float(item[count_pos])
        if not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError("invalid histogram count")
        idx = int(math.floor((bucket - edges[0]) / step + 0.5))
        idx = max(0, min(B - 1, idx))
        counts[idx] += cnt
    return [_to_number(x) for x in counts]


def bmax_otsu(payload):
    """
    Pure Bmax/Otsu calculation. Performs no GEE/file/network I/O.
    """
    edges = [float(x) for x in payload["bin_edges"]]
    if len(edges) < 2:
        raise ValueError("at least two edges are required")
    B = len(edges) - 1
    for i in range(B):
        if not (math.isfinite(edges[i]) and math.isfinite(edges[i + 1])):
            raise ValueError("non-finite edge")
        if not edges[i] < edges[i + 1]:
            raise ValueError("edges must be strictly increasing")

    tiles = payload["tiles"]
    if len(tiles) == 0:
        raise ValueError("empty tile list")

    cutoff = float(payload["bmax_cutoff"])
    lo, hi = [float(x) for x in payload["threshold_range"]]
    if not (0.0 < cutoff < 1.0):
        raise ValueError("invalid bmax cutoff")
    if lo > hi:
        raise ValueError("invalid threshold range")

    centers = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    split_indices = [
        s for s in range(B - 1)
        if edges[s + 1] >= lo and edges[s + 1] <= hi
    ]

    def histogram_stats(counts):
        if len(counts) != B:
            raise ValueError("histogram length mismatch")
        total = 0.0
        positive_bins = 0
        parsed = []
        for value in counts:
            try:
                c = float(value)
            except (TypeError, ValueError):
                raise ValueError("non-numeric histogram count")
            if not math.isfinite(c) or c < 0.0:
                raise ValueError("invalid histogram count")
            parsed.append(c)
            total += c
            if c > 0.0:
                positive_bins += 1

        if total <= 0.0 or positive_bins < 2:
            return None

        cum_count = [0.0] * (B + 1)
        cum_moment = [0.0] * (B + 1)
        for k in range(B):
            c = parsed[k]
            cum_count[k + 1] = cum_count[k] + c
            cum_moment[k + 1] = cum_moment[k] + c * centers[k]

        total = cum_count[B]
        total_moment = cum_moment[B]
        mean_total = total_moment / total

        variance_total = 0.0
        for k in range(B):
            diff = centers[k] - mean_total
            variance_total += parsed[k] * diff * diff
        variance_total /= total

        if not (variance_total > 0.0):
            return None

        etas = {}
        for s in split_indices:
            c0 = cum_count[s + 1]
            c1 = total - c0
            if c0 <= 0.0 or c1 <= 0.0:
                continue
            m0 = cum_moment[s + 1] / c0
            m1 = (total_moment - cum_moment[s + 1]) / c1
            eta = ((c0 / total) * (c1 / total)
                   * ((m0 - m1) ** 2) / variance_total)
            if math.isfinite(eta):
                etas[s] = eta
        return etas

    tile_bmax = []
    for tile in tiles:
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid tile pixel counts")

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        stats = histogram_stats(tile["counts"])
        if stats is None or len(stats) == 0:
            tile_bmax.append(None)
            continue
        tile_bmax.append(float(max(stats.values())))

    selected_tiles = [
        idx for idx, value in enumerate(tile_bmax)
        if value is not None and value > cutoff
    ]

    if len(selected_tiles) == 0:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [0.0] * B
    for t in selected_tiles:
        counts = tiles[t]["counts"]
        if len(counts) != B:
            raise ValueError("histogram length mismatch")
        for k in range(B):
            pooled[k] += float(counts[k])

    pooled_stats = histogram_stats(pooled)
    if pooled_stats is None or len(pooled_stats) == 0:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(pooled_stats.values())
    chosen = None
    for s in sorted(pooled_stats.keys()):
        if pooled_stats[s] >= eta_max - 1e-12:
            chosen = s
            break
    if chosen is None:
        chosen = max(pooled_stats, key=lambda s: pooled_stats[s])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(chosen),
        "threshold": float(edges[chosen + 1]),
        "criterion": float(pooled_stats[chosen]),
    }


def _receipt_ok(receipt):
    if receipt is None:
        return False
    if isinstance(receipt, dict):
        for key in ("error", "error_message", "errorMessage"):
            if receipt.get(key):
                return False
        for key in ("status", "state"):
            value = receipt.get(key)
            if isinstance(value, str) and value.lower() in (
                "error", "failed", "failure", "cancelled", "canceled"
            ):
                return False
    return True


def _pick(mapping, needles):
    for key, value in mapping.items():
        kl = str(key).lower()
        for needle in needles:
            if needle in kl:
                return value
    return None


def _build_image(value, preferred_band):
    import ee

    if isinstance(value, str):
        img = ee.Image(value)
        source_id = value
    else:
        img = value
        source_id = None

    try:
        names = img.bandNames().getInfo()
    except Exception:
        if source_id is None:
            raise
        img = ee.ImageCollection(source_id).first()
        names = img.bandNames().getInfo()

    if preferred_band and names and preferred_band in names:
        return img.select(preferred_band)
    return img.select(0)


def main():
    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    import runner_io_main

    raw = runner_io_main.get_inputs()

    if isinstance(raw, dict):
        county_raw = _pick(raw, ["county"])
        wc_raw = _pick(raw, ["waterclass", "water_class", "jrc_water"])
        vo_raw = _pick(raw, ["valid_obs", "validobs", "valid"])
        if county_raw is None or wc_raw is None or vo_raw is None:
            raise RuntimeError("unexpected get_inputs mapping")
    else:
        county_raw, wc_raw, vo_raw = raw[0], raw[1], raw[2]

    import ee

    county_img = _build_image(county_raw, "b1")
    wc = _build_image(wc_raw, "waterClass")
    vo = _build_image(vo_raw, "valid_obs")

    crs = task["crs"]
    transform = [float(x) for x in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task.get("tile_size", 512))
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = int(task.get("tile_scale", 4))

    hist_min = float(task["histogram"]["min"])
    hist_max = float(task["histogram"]["max"])
    hist_bins = int(task["histogram"]["bins"])

    threshold_range = [float(x) for x in task["threshold_range"]]
    bmax_cutoff = float(task["bmax_cutoff"])

    nx = width // tile_size
    ny = height // tile_size
    tile_pixels = tile_size * tile_size

    proj = ee.Projection(crs)
    a, b, c, d, e, f = transform

    def rect_for(row_start, row_end, col_start, col_end):
        xs = []
        ys = []
        for row in (row_start, row_end):
            for col in (col_start, col_end):
                xs.append(a * col + b * row + c)
                ys.append(d * col + e * row + f)
        return ee.Geometry.Rectangle(
            [min(xs), min(ys), max(xs), max(ys)],
            proj=proj,
            geodesic=False,
        )

    county_keep = county_img.select(0).eq(1)
    county_keep = county_keep.updateMask(county_keep)

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    hist_reducer = ee.Reducer.fixedHistogram(
        hist_min, hist_max, hist_bins, False
    ).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    bin_edges = [
        hist_min + i * ((hist_max - hist_min) / hist_bins)
        for i in range(hist_bins + 1)
    ]

    date_results = {}

    for date_name, vv in (("pre", pre_vv), ("post", post_vv)):
        vv_county = vv.updateMask(county_keep)
        counts_list = []
        valid_list = []

        for i in range(ny):
            row_start = i * tile_size
            row_end = row_start + tile_size
            for j in range(nx):
                col_start = j * tile_size
                col_end = col_start + tile_size
                region = rect_for(row_start, row_end, col_start, col_end)

                hist_res = vv_county.reduceRegion(
                    reducer=hist_reducer,
                    geometry=region,
                    crs=crs,
                    crsTransform=transform,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False,
                ).getInfo()
                counts = _parse_hist(
                    _extract_value(hist_res, "VV"), bin_edges
                )

                count_res = vv_county.reduceRegion(
                    reducer=count_reducer,
                    geometry=region,
                    crs=crs,
                    crsTransform=transform,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False,
                ).getInfo()
                valid_pixels = _parse_count(_extract_value(count_res, "VV"))

                counts_list.append(counts)
                valid_list.append(valid_pixels)

        tiles = []
        for idx in range(nx * ny):
            tiles.append({
                "counts": counts_list[idx],
                "valid_pixels": int(valid_list[idx]),
                "tile_pixels": int(tile_pixels),
            })

        result = bmax_otsu({
            "bin_edges": bin_edges,
            "tiles": tiles,
            "bmax_cutoff": bmax_cutoff,
            "threshold_range": threshold_range,
        })
        selected = [int(x) for x in result["selected_tiles"]]

        pooled_counts = [0] * hist_bins
        for t in selected:
            for k in range(hist_bins):
                pooled_counts[k] += counts_list[t][k]
        pooled_counts = [_to_number(x) for x in pooled_counts]

        date_results[date_name] = {
            "status": result["status"],
            "tile_valid_pixels": [int(x) for x in valid_list],
            "tile_bmax": [
                None if v is None else float(v) for v in result["tile_bmax"]
            ],
            "selected_tiles": selected,
            "split_index": (
                None if result["split_index"] is None
                else int(result["split_index"])
            ),
            "threshold": (
                None if result["threshold"] is None
                else float(result["threshold"])
            ),
            "criterion": (
                None if result["criterion"] is None
                else float(result["criterion"])
            ),
            "pooled_histogram_counts": pooled_counts,
        }

    wc_masked = wc.mask().eq(0)
    explicit_known = (
        wc.eq(1).unmask(0)
        .Or(wc.eq(2).unmask(0))
        .Or(wc.eq(3).unmask(0))
        .eq(1)
    )
    known_from_obs = wc_masked.And(vo.gt(0).unmask(0).eq(1))
    known_mask = explicit_known.Or(known_from_obs).eq(1)
    permanent = wc.eq(3).unmask(0).eq(1)

    def masked_output(name):
        return (
            ee.Image.constant(0)
            .rename(name)
            .updateMask(ee.Image.constant(0))
            .toUint8()
        )

    pre_status = date_results["pre"]["status"]
    post_status = date_results["post"]["status"]

    if pre_status == "OK":
        pre_water = (
            pre_vv
            .lt(float(date_results["pre"]["threshold"]))
            .rename("pre_water")
            .updateMask(county_keep)
            .toUint8()
        )
    else:
        pre_water = masked_output("pre_water")

    if post_status == "OK":
        post_water = (
            post_vv
            .lt(float(date_results["post"]["threshold"]))
            .rename("post_water")
            .updateMask(county_keep)
            .toUint8()
        )
    else:
        post_water = masked_output("post_water")

    if pre_status == "OK" and post_status == "OK":
        flood = (
            post_water
            .And(pre_water.Not())
            .And(permanent.Not())
            .rename("flood")
            .updateMask(known_mask)
            .updateMask(county_keep)
            .toUint8()
        )
    else:
        flood = masked_output("flood")

    images = {
        "pre_water": pre_water,
        "post_water": post_water,
        "flood": flood,
    }

    outputs = {}
    for name in ("pre_water", "post_water", "flood"):
        outputs[name] = runner_io_main.save_raster(images[name], name)

    exports_ok = all(_receipt_ok(outputs[name]) for name in images)
    top_status = (
        "OK"
        if pre_status == "OK" and post_status == "OK" and exports_ok
        else "NO_BIMODAL_TILE"
    )

    final = {
        "status": top_status,
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
