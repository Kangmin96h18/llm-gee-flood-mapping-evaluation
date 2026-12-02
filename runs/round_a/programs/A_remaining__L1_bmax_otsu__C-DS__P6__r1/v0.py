import json
import math
from pathlib import Path


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        f = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(f)


def _invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _validate_and_extract(data):
    if not isinstance(data, dict):
        return None
    if "bin_edges" not in data or "tiles" not in data or "bmax_cutoff" not in data or "threshold_range" not in data:
        return None

    edges_raw = data["bin_edges"]
    if not isinstance(edges_raw, list) or len(edges_raw) < 2:
        return None
    edges = []
    for value in edges_raw:
        if not _is_finite_number(value):
            return None
        edges.append(float(value))
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            return None

    cutoff_raw = data["bmax_cutoff"]
    if not _is_finite_number(cutoff_raw):
        return None
    cutoff = float(cutoff_raw)
    if not (0.0 < cutoff < 1.0):
        return None

    range_raw = data["threshold_range"]
    if not isinstance(range_raw, list) or len(range_raw) != 2:
        return None
    if not _is_finite_number(range_raw[0]) or not _is_finite_number(range_raw[1]):
        return None
    lo = float(range_raw[0])
    hi = float(range_raw[1])
    if lo > hi:
        return None

    tiles_raw = data["tiles"]
    if not isinstance(tiles_raw, list) or len(tiles_raw) == 0:
        return None

    bin_count = len(edges) - 1
    counts_list = []
    valid_pixels_list = []
    tile_pixels_list = []

    for tile in tiles_raw:
        if not isinstance(tile, dict):
            return None
        if "counts" not in tile or "valid_pixels" not in tile or "tile_pixels" not in tile:
            return None

        counts_raw = tile["counts"]
        if not isinstance(counts_raw, list) or len(counts_raw) != bin_count:
            return None
        counts = []
        for value in counts_raw:
            if not _is_finite_number(value):
                return None
            count = float(value)
            if count < 0.0:
                return None
            counts.append(count)

        valid_pixels = tile["valid_pixels"]
        tile_pixels = tile["tile_pixels"]
        if type(valid_pixels) is not int or type(tile_pixels) is not int:
            return None
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return None

        counts_list.append(counts)
        valid_pixels_list.append(valid_pixels)
        tile_pixels_list.append(tile_pixels)

    return edges, counts_list, valid_pixels_list, tile_pixels_list, cutoff, lo, hi


def _scale_all_counts(counts_list):
    max_count = 0.0
    for counts in counts_list:
        for count in counts:
            if count > max_count:
                max_count = count
    if max_count == 0.0:
        return counts_list
    return [[count / max_count for count in counts] for counts in counts_list]


def _prepare_stats(counts, centers):
    n = len(counts)
    total = math.fsum(counts)
    if not (total > 0.0) or not math.isfinite(total):
        return None

    positive_bins = 0
    for count in counts:
        if count > 0.0:
            positive_bins += 1
    if positive_bins < 2:
        return None

    ref = centers[0]
    span = 0.0
    max_abs = 0.0
    for center in centers:
        absolute = abs(center)
        if absolute > max_abs:
            max_abs = absolute
        difference = center - ref
        if math.isfinite(difference):
            distance = abs(difference)
            if distance > span:
                span = distance
        else:
            span = math.inf

    if math.isfinite(span) and span > 0.0:
        scale = span
        shifted = [(center - ref) / scale for center in centers]
    elif max_abs > 0.0 and math.isfinite(max_abs):
        scale = max_abs
        shifted = [center / scale - ref / scale for center in centers]
    else:
        return None

    mean_shifted = math.fsum(count * z for count, z in zip(counts, shifted)) / total
    centered = [z - mean_shifted for z in shifted]
    variance = math.fsum(count * z * z for count, z in zip(counts, centered)) / total
    if not (variance > 0.0) or not math.isfinite(variance):
        return None

    count_prefix = [0.0] * (n + 1)
    weighted_prefix = [0.0] * (n + 1)
    for i in range(n):
        count = counts[i]
        count_prefix[i + 1] = count_prefix[i] + count
        weighted_prefix[i + 1] = weighted_prefix[i] + count * centered[i]

    effective_total = count_prefix[-1]
    if not (effective_total > 0.0):
        return None
    return effective_total, count_prefix, weighted_prefix, variance, weighted_prefix[-1]


def _eta_for_split(split, stats):
    total, count_prefix, weighted_prefix, variance, total_weighted = stats
    count0 = count_prefix[split + 1]
    count1 = total - count0
    if count0 <= 0.0 or count1 <= 0.0:
        return None

    weighted0 = weighted_prefix[split + 1]
    weighted1 = total_weighted - weighted0
    mean0 = weighted0 / count0
    mean1 = weighted1 / count1
    difference = mean0 - mean1
    value = (count0 / total) * (count1 / total) * difference * difference / variance
    if not math.isfinite(value):
        return None
    return float(value)


def _no_bimodal_result(tile_bmax):
    return {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _solve(data):
    extracted = _validate_and_extract(data)
    if extracted is None:
        return _invalid_result()

    edges, counts_list, valid_pixels_list, tile_pixels_list, cutoff, lo, hi = extracted
    bin_count = len(edges) - 1
    centers = [0.5 * edges[i] + 0.5 * edges[i + 1] for i in range(bin_count)]
    candidate_splits = [
        split for split in range(bin_count - 1)
        if lo <= edges[split + 1] <= hi
    ]

    counts_list = _scale_all_counts(counts_list)
    tile_bmax = []

    for tile_index, counts in enumerate(counts_list):
        if 2 * valid_pixels_list[tile_index] < tile_pixels_list[tile_index]:
            tile_bmax.append(None)
            continue
        if not candidate_splits:
            tile_bmax.append(None)
            continue

        stats = _prepare_stats(counts, centers)
        if stats is None:
            tile_bmax.append(None)
            continue

        best = None
        for split in candidate_splits:
            value = _eta_for_split(split, stats)
            if value is not None and (best is None or value > best):
                best = value
        tile_bmax.append(None if best is None else float(best))

    output_bmax = [None if value is None else float(value) for value in tile_bmax]
    selected = [
        index for index, value in enumerate(tile_bmax)
        if value is not None and value > cutoff
    ]

    if not selected:
        return _no_bimodal_result(output_bmax)

    pooled = [
        math.fsum(counts_list[index][bin_index] for index in selected)
        for bin_index in range(bin_count)
    ]
    pooled_stats = _prepare_stats(pooled, centers)
    if pooled_stats is None:
        return _no_bimodal_result(output_bmax)

    values = []
    best_value = None
    for split in candidate_splits:
        value = _eta_for_split(split, pooled_stats)
        if value is not None:
            values.append((split, value))
            if best_value is None or value > best_value:
                best_value = value

    if best_value is None:
        return _no_bimodal_result(output_bmax)

    chosen_split = None
    chosen_value = None
    cutoff_for_selection = best_value - 1e-12
    for split, value in values:
        if value >= cutoff_for_selection:
            chosen_split = split
            chosen_value = value
            break

    if chosen_split is None:
        return _no_bimodal_result(output_bmax)

    return {
        "status": "OK",
        "tile_bmax": output_bmax,
        "selected_tiles": [int(index) for index in selected],
        "split_index": int(chosen_split),
        "threshold": float(edges[chosen_split + 1]),
        "criterion": float(chosen_value),
    }


def main():
    try:
        input_text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(input_text)
        result = _solve(data)
    except Exception:
        result = _invalid_result()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
