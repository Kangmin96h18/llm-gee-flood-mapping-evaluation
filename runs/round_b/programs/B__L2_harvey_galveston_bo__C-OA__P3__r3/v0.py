import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax values and the pooled Otsu split without I/O."""
    edges = [float(v) for v in payload["bin_edges"]]
    bins = len(edges) - 1
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0
               for i in range(bins)]
    lo, hi = payload["threshold_range"]
    candidates = [s for s in range(bins - 1)
                  if lo <= edges[s + 1] <= hi]
    cutoff = float(payload["bmax_cutoff"])
    tiles = payload["tiles"]

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2:
            return []
        # Scaling first also accommodates large or fractional histogram counts.
        largest = max(counts)
        scaled = [float(c / largest) for c in counts]
        total = math.fsum(scaled)
        weights = [c / total for c in scaled]
        mean = math.fsum(w * x for w, x in zip(weights, centres))
        variance = math.fsum(w * (x - mean) ** 2
                             for w, x in zip(weights, centres))
        values = []
        for s in candidates:
            p0 = math.fsum(weights[:s + 1])
            p1 = math.fsum(weights[s + 1:])
            if p0 == 0 or p1 == 0:
                continue
            m0 = math.fsum(weights[i] * centres[i]
                           for i in range(s + 1)) / p0
            m1 = math.fsum(weights[i] * centres[i]
                           for i in range(s + 1, bins)) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        value = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            values = criteria(tile["counts"])
            if values:
                value = max(eta for _, eta in values)
        tile_bmax.append(value)
        if value is not None and value > cutoff:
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

    pooled = [math.fsum(tiles[t]["counts"][i] for t in selected)
              for i in range(bins)]
    values = criteria(pooled)
    if not values:
        raise ArithmeticError("Selected histograms have no pooled candidate")
    maximum = max(eta for _, eta in values)
    split, criterion = next((s, eta) for s, eta in values
                            if eta >= maximum - 1e-12)
    result.update(
        status="OK",
        split_index=int(split),
        threshold=float(edges[split + 1]),
        criterion=float(criterion),
    )
    return result


def tile_rectangle(ee, cfg, row, col, height, width):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * x + b * y + c, d * x + e * y + f)
        for x, y in (
            (col, row),
            (col + width, row),
            (col, row + height),
            (col + width, row + height),
        )
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_arguments(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")
    counts = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed histogram row")
        left, count = pair
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram value")
        left, count = float(left), float(count)
        if (not math.isfinite(left)
                or abs(left - edges[i]) > 1e-9
                or not math.isfinite(count)
                or count < 0
                or not count.is_integer()):
            raise ValueError("Invalid fixed histogram edge or count")
        counts.append(int(count))
    return counts


def parse_valid_count(raw, tile_pixels):
    if raw is None:
        return 0
    if isinstance(raw, bool):
        raise ValueError("Boolean valid-pixel count")
    value = float(raw)
    if (not math.isfinite(value) or not value.is_integer()
            or not 0 <= value <= tile_pixels):
        raise ValueError("Invalid valid-pixel count")
    return int(value)


def analyse(ee, image, cfg, edges):
    size = cfg["tile_size"]
    rectangles = []
    for row in range(0, cfg["height"], size):
        for col in range(0, cfg["width"], size):
            height = min(size, cfg["height"] - row)
            width = min(size, cfg["width"] - col)
            rectangles.append((
                tile_rectangle(ee, cfg, row, col, height, width),
                height * width,
            ))

    histogram = cfg["histogram"]
    hist_reducer = ee.Reducer.fixedHistogram(
        histogram["min"], histogram["max"], histogram["bins"], False
    ).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    tiles = []
    # Small batches limit simultaneous server-side aggregations while avoiding
    # a separate network round trip for every individual reduction.
    for start in range(0, len(rectangles), 8):
        requests = []
        batch = rectangles[start:start + 8]
        for geometry, _ in batch:
            args = reduction_arguments(cfg, geometry)
            requests.append(ee.Dictionary({
                "histogram": image.reduceRegion(
                    reducer=hist_reducer, **args
                ),
                "valid": image.reduceRegion(
                    reducer=count_reducer, **args
                ),
            }))
        reduced = ee.List(requests).getInfo()
        if not isinstance(reduced, list) or len(reduced) != len(batch):
            raise ValueError("Incomplete tile reduction response")
        for record, (_, tile_pixels) in zip(reduced, batch):
            histogram_result = record.get("histogram") or {}
            valid_result = record.get("valid") or {}
            tiles.append({
                "counts": parse_histogram(histogram_result.get("VV"), edges),
                "valid_pixels": parse_valid_count(
                    valid_result.get("VV"), tile_pixels
                ),
                "tile_pixels": int(tile_pixels),
            })

    answer = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })
    pooled = [
        sum(tiles[t]["counts"][i] for t in answer["selected_tiles"])
        for i in range(len(edges) - 1)
    ]
    date_result = {
        "status": answer["status"],
        "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
        "tile_bmax": answer["tile_bmax"],
        "selected_tiles": answer["selected_tiles"],
        "split_index": answer["split_index"],
        "threshold": answer["threshold"],
        "criterion": answer["criterion"],
        "pooled_histogram_counts": pooled,
    }
    if answer["status"] == "OK":
        water = image.lt(answer["threshold"])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return date_result, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede all Earth Engine calls here.
    county = inputs["county_mask"]

    histogram = cfg["histogram"]
    bins = histogram["bins"]
    edges = [
        histogram["min"]
        + i * (histogram["max"] - histogram["min"]) / bins
        for i in range(bins + 1)
    ]
    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }
    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse(ee, images[date], cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observations = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observations))
    permanent = wc.eq(3).unmask(0, False)

    both_ok = all(dates[date]["status"] == "OK"
                  for date in ("pre", "post"))
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    outputs = {}
    for name, image in (
        ("pre_water", water["pre"]),
        ("post_water", water["post"]),
        ("flood", flood),
    ):
        receipt = rio.save_raster(image, name)
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)
        outputs[name] = receipt

    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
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
