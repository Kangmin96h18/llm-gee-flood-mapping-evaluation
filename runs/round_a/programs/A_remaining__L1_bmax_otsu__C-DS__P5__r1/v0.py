import json
import math
from pathlib import Path


def to_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    try:
        result = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError("not representable as float")
    if not math.isfinite(result):
        raise ValueError("not finite")
    return result


def to_int(value):
    if isinstance(value, bool):
        raise ValueError("not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError("not an integer")
        return int(value)
    raise ValueError("not an integer")


def validate_and_prepare(data):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")

    try:
        raw_edges = data["bin_edges"]
        raw_tiles = data["tiles"]
        raw_cutoff = data["bmax_cutoff"]
        raw_range = data["threshold_range"]
    except (KeyError, TypeError):
        raise ValueError("missing input field")

    if not isinstance(raw_edges, list) or len(raw_edges) < 2:
        raise ValueError("bin_edges must contain at least two edges")

    edge_floats = [to_float(edge) for edge in raw_edges]
    for i in range(len(raw_edges) - 1):
        if not (raw_edges[i] < raw_edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    bin_count = len(raw_edges) - 1

    if not isinstance(raw_tiles, list) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    cutoff = to_float(raw_cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must lie strictly between 0 and 1")

    if not isinstance(raw_range, list) or len(raw_range) != 2:
        raise ValueError("threshold_range must contain two numbers")
    range_lo, range_hi = raw_range[0], raw_range[1]
    to_float(range_lo)
    to_float(range_hi)
    if range_lo > range_hi:
        raise ValueError("threshold_range must be ordered")

    tiles = []
    for raw_tile in raw_tiles:
        if not isinstance(raw_tile, dict):
            raise ValueError("tile must be an object")
        try:
            raw_counts = raw_tile["counts"]
            raw_valid_pixels = raw_tile["valid_pixels"]
            raw_tile_pixels = raw_tile["tile_pixels"]
        except (KeyError, TypeError):
            raise ValueError("missing tile field")

        if not isinstance(raw_counts, list) or len(raw_counts) != bin_count:
            raise ValueError("counts length does not match bin_edges")

        counts = []
        for raw_count in raw_counts:
            count = to_float(raw_count)
            if count < 0.0:
                raise ValueError("negative count")
            counts.append(count)

        valid_pixels = to_int(raw_valid_pixels)
        tile_pixels = to_int(raw_tile_pixels)
        if tile_pixels <= 0:
            raise ValueError("tile_pixels must be positive")
        if valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid valid_pixels")

        tiles.append(
            {
                "counts": counts,
                "valid_pixels": valid_pixels,
                "tile_pixels": tile_pixels,
            }
        )

    centers = [
        edge_floats[i] * 0.5 + edge_floats[i + 1] * 0.5
        for i in range(bin_count)
    ]
    reference = centers[0]
    shifted_centers = [center - reference for center in centers]

    candidates = []
    for split in range(bin_count - 1):
        edge = raw_edges[split + 1]
        if range_lo <= edge <= range_hi:
            candidates.append(split)

    return raw_edges, shifted_centers, candidates, cutoff, tiles


def compute_eta_entries(counts, centers, candidates):
    bin_count = len(counts)
    total = math.fsum(counts)
    if total <= 0.0 or not math.isfinite(total):
        return None

    positive_bins = 0
    for count in counts:
        if count > 0.0:
            positive_bins += 1
    if positive_bins < 2:
        return None

    weights = [count / total for count in counts]

    prefix_weight = [0.0] * (bin_count + 1)
    prefix_weighted_center = [0.0] * (bin_count + 1)
    for i in range(bin_count):
        prefix_weight[i + 1] = prefix_weight[i] + weights[i]
        prefix_weighted_center[i + 1] = (
            prefix_weighted_center[i] + weights[i] * centers[i]
        )

    weight_sum = prefix_weight[bin_count]
    weighted_center_sum = prefix_weighted_center[bin_count]
    if (
        weight_sum <= 0.0
        or not math.isfinite(weight_sum)
        or not math.isfinite(weighted_center_sum)
    ):
        return None

    mean = weighted_center_sum / weight_sum
    variance = math.fsum(
        weights[i] * (centers[i] - mean) * (centers[i] - mean)
        for i in range(bin_count)
    ) / weight_sum
    if variance <= 0.0 or not math.isfinite(variance):
        return None

    entries = []
    for split in candidates:
        class0_weight = prefix_weight[split + 1]
        class1_weight = weight_sum - class0_weight
        if class0_weight <= 0.0 or class1_weight <= 0.0:
            continue

        class0_center_sum = prefix_weighted_center[split + 1]
        class1_center_sum = weighted_center_sum - class0_center_sum
        mean0 = class0_center_sum / class0_weight
        mean1 = class1_center_sum / class1_weight

        difference = mean0 - mean1
        eta = (
            (class0_weight / weight_sum)
            * (class1_weight / weight_sum)
            * difference
            * difference
            / variance
        )
        if math.isfinite(eta):
            entries.append((split, eta))

    return entries


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def no_bimodal_result(tile_bmax):
    return {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def solve(data):
    raw_edges, shifted_centers, candidates, cutoff, tiles = validate_and_prepare(data)
    bin_count = len(raw_edges) - 1

    tile_bmax = []
    selected_tiles = []

    for index, tile in enumerate(tiles):
        eligible = 2 * tile["valid_pixels"] >= tile["tile_pixels"]
        bmax = None

        if eligible:
            entries = compute_eta_entries(
                tile["counts"], shifted_centers, candidates
            )
            if entries:
                bmax = max(eta for _, eta in entries)

        tile_bmax.append(bmax)
        if bmax is not None and bmax > cutoff:
            selected_tiles.append(index)

    if not selected_tiles:
        return no_bimodal_result(tile_bmax)

    pooled_counts = [0.0] * bin_count
    for index in selected_tiles:
        counts = tiles[index]["counts"]
        for i in range(bin_count):
            pooled_counts[i] += counts[i]

    pooled_entries = compute_eta_entries(
        pooled_counts, shifted_centers, candidates
    )
    if not pooled_entries:
        return no_bimodal_result(tile_bmax)

    eta_max = max(eta for _, eta in pooled_entries)
    chosen_split = None
    chosen_eta = None
    for split, eta in pooled_entries:
        if eta >= eta_max - 1e-12:
            chosen_split = split
            chosen_eta = eta
            break

    if chosen_split is None:
        return no_bimodal_result(tile_bmax)

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(index) for index in selected_tiles],
        "split_index": int(chosen_split),
        "threshold": raw_edges[chosen_split + 1],
        "criterion": float(chosen_eta),
    }


def main():
    try:
        input_text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(input_text)
        result = solve(data)
    except Exception:
        result = invalid_result()

    try:
        Path("result.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    except Exception:
        # Last-resort structured output if the normal serialization path fails.
        Path("result.json").write_text(
            json.dumps(invalid_result(), ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
