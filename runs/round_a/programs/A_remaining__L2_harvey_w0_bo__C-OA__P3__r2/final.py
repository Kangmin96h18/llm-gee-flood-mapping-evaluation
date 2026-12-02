import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu using only the payload."""
    edges = [float(v) for v in payload["bin_edges"]]
    bins = len(edges) - 1
    if bins < 1 or not all(math.isfinite(v) for v in edges):
        raise ValueError("Invalid bin edges")
    if any(edges[i] >= edges[i + 1] for i in range(bins)):
        raise ValueError("Bin edges must increase strictly")

    lo, hi = map(float, payload["threshold_range"])
    cutoff = float(payload["bmax_cutoff"])
    if not lo <= hi or not 0 < cutoff < 1:
        raise ValueError("Invalid threshold parameters")

    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("No tiles supplied")

    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0
               for i in range(bins)]
    candidates = [s for s in range(bins - 1)
                  if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2 or not candidates:
            return []
        # Scaling counts leaves all probabilities and criteria unchanged.
        largest = max(counts)
        weights = [c / largest for c in counts]
        total = math.fsum(weights)
        mean = math.fsum(w * x for w, x in zip(weights, centres)) / total
        variance = math.fsum(
            w * (x - mean) ** 2 for w, x in zip(weights, centres)
        ) / total

        values = []
        for s in candidates:
            left = math.fsum(weights[:s + 1])
            right = math.fsum(weights[s + 1:])
            if left == 0 or right == 0:
                continue
            mean0 = math.fsum(
                weights[i] * centres[i] for i in range(s + 1)
            ) / left
            mean1 = math.fsum(
                weights[i] * centres[i] for i in range(s + 1, bins)
            ) / right
            eta = ((left / total) * (right / total)
                   * (mean0 - mean1) ** 2 / variance)
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            values.append((s, float(eta)))
        return values

    all_counts = []
    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        if len(counts) != bins or any(
            not math.isfinite(c) or c < 0 for c in counts
        ):
            raise ValueError("Invalid counts")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (isinstance(valid, bool) or isinstance(pixels, bool)
                or int(valid) != valid or int(pixels) != pixels
                or pixels <= 0 or valid < 0 or valid > pixels):
            raise ValueError("Invalid tile pixel counts")
        all_counts.append(counts)
        values = criteria(counts) if 2 * valid >= pixels else []
        maximum = max((v for _, v in values), default=None)
        tile_bmax.append(maximum)
        if maximum is not None and maximum > cutoff:
            selected.append(int(index))

    result = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not selected:
        return result

    pooled = [math.fsum(all_counts[t][b] for t in selected)
              for b in range(bins)]
    values = criteria(pooled)
    if not values:
        raise ValueError("Selected histograms have no pooled candidate")
    maximum = max(v for _, v in values)
    split, criterion = next(
        (s, v) for s, v in values if v >= maximum - 1e-12
    )
    result.update({
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    })
    return result


def tile_rectangle(ee, cfg, row, col, size):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * cc + b * rr + c, d * cc + e * rr + f)
        for rr, cc in (
            (row, col), (row, col + size),
            (row + size, col), (row + size, col + size)
        )
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def decode_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")
    counts = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram row")
        left, count = entry
        if (not isinstance(left, (int, float))
                or not math.isfinite(left)
                or abs(left - edges[index]) > 1e-10):
            raise ValueError("Unexpected histogram bin edge")
        if (not isinstance(count, (int, float))
                or not math.isfinite(count) or count < 0
                or int(count) != count):
            raise ValueError("Invalid unweighted histogram count")
        counts.append(int(count))
    return counts


def analyse(ee, image, cfg):
    spec = cfg["histogram"]
    bins = int(spec["bins"])
    edges = [
        spec["min"] + i * (spec["max"] - spec["min"]) / bins
        for i in range(bins + 1)
    ]
    size = int(cfg["tile_size"])
    positions = [
        (row, col)
        for row in range(0, cfg["height"], size)
        for col in range(0, cfg["width"], size)
    ]
    histogram_reducer = ee.Reducer.fixedHistogram(
        spec["min"], spec["max"], bins, False
    ).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    tiles = []
    # Small batches keep the number of concurrent server aggregations bounded.
    for start in range(0, len(positions), 4):
        pending = []
        for row, col in positions[start:start + 4]:
            args = reduction_args(
                cfg, tile_rectangle(ee, cfg, row, col, size)
            )
            hist = image.reduceRegion(
                reducer=histogram_reducer, **args
            ).get("VV")
            valid = image.reduceRegion(
                reducer=count_reducer, **args
            ).get("VV")
            pending.append(ee.Dictionary({
                "histogram": hist,
                "valid_pixels": valid,
            }))
        batch = ee.List(pending).getInfo()
        for item in batch:
            valid = item.get("valid_pixels")
            valid = 0 if valid is None else valid
            if (not isinstance(valid, (int, float))
                    or not math.isfinite(valid)
                    or int(valid) != valid
                    or not 0 <= valid <= size * size):
                raise ValueError("Malformed valid-pixel count")
            tiles.append({
                "counts": decode_histogram(item.get("histogram"), edges),
                "valid_pixels": int(valid),
                "tile_pixels": size * size,
            })

    decision = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })
    selected = decision["selected_tiles"]
    pooled = [
        sum(tiles[t]["counts"][b] for t in selected)
        for b in range(bins)
    ]
    date_result = {
        "status": decision["status"],
        "tile_valid_pixels": [t["valid_pixels"] for t in tiles],
        "tile_bmax": decision["tile_bmax"],
        "selected_tiles": selected,
        "split_index": decision["split_index"],
        "threshold": decision["threshold"],
        "criterion": decision["criterion"],
        "pooled_histogram_counts": pooled,
    }
    if decision["status"] == "OK":
        water = image.lt(decision["threshold"])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return date_result, water.rename("water")


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], water[date] = analyse(ee, image, cfg)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_absent = wc.mask().unmask(0, False).Not()
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_absent.And(observed))
    permanent = wc.eq(3).unmask(0, False)

    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    export_images = {
        "pre_water": water["pre"],
        "post_water": water["post"],
        "flood": flood,
    }
    outputs = {}
    for name in ("pre_water", "post_water", "flood"):
        receipt = rio.save_raster(export_images[name], name)
        outputs[name] = receipt
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)

    status = (
        "OK" if all(dates[d]["status"] == "OK" for d in ("pre", "post"))
        else "NO_BIMODAL_TILE"
    )
    result = {
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
