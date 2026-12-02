import json
import math
from pathlib import Path


def _finite_float(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _histogram_stats(counts, centers):
    total = math.fsum(counts)
    if total == 0.0:
        return None

    positive_bins = 0
    for count in counts:
        if count > 0.0:
            positive_bins += 1
    if positive_bins < 2:
        return None

    weighted_sum = math.fsum(
        count * center for count, center in zip(counts, centers)
    )
    mean = weighted_sum / total

    variance = math.fsum(
        count * (center - mean) * (center - mean)
        for count, center in zip(counts, centers)
    ) / total

    # Mathematically this is positive because at least two bins have positive
    # count and bin centres are strictly increasing. The fallback only guards
    # against extreme floating-point underflow.
    if variance <= 0.0:
        second_moment = math.fsum(
            count * center * center for count, center in zip(counts, centers)
        )
        variance = second_moment / total - mean * mean

    if variance <= 0.0 or not math.isfinite(variance):
        return None

    return total, weighted_sum, variance


def _bmax(counts, centers, edges, lo, hi):
    stats = _histogram_stats(counts, centers)
    if stats is None:
        return None

    total, weighted_total, variance = stats
    bin_count = len(counts)

    prefix_count = 0.0
    prefix_weight = 0.0
    best = None

    for split in range(bin_count - 1):
        count = counts[split]
        prefix_count += count
        prefix_weight += count * centers[split]

        edge = edges[split + 1]
        if not (lo <= edge <= hi):
            continue

        count0 = prefix_count
        count1 = total - prefix_count
        if count0 <= 0.0 or count1 <= 0.0:
            continue

        weight0 = prefix_weight
        weight1 = weighted_total - prefix_weight

        numerator = weight0 * count1 - weight1 * count0
        denominator = total * total * count0 * count1 * variance
        if denominator <= 0.0:
            continue

        eta = (numerator * numerator) / denominator
        if best is None or eta > best:
            best = eta

    return best


def _otsu_split(counts, centers, edges, lo, hi):
    stats = _histogram_stats(counts, centers)
    if stats is None:
        return None

    total, weighted_total, variance = stats
    bin_count = len(counts)

    prefix_count = 0.0
    prefix_weight = 0.0
    candidates = []

    for split in range(bin_count - 1):
        count = counts[split]
        prefix_count += count
        prefix_weight += count * centers[split]

        edge = edges[split + 1]
        if not (lo <= edge <= hi):
            continue

        count0 = prefix_count
        count1 = total - prefix_count
        if count0 <= 0.0 or count1 <= 0.0:
            continue

        weight0 = prefix_weight
        weight1 = weighted_total - prefix_weight

        numerator = weight0 * count1 - weight1 * count0
        denominator = total * total * count0 * count1 * variance
        if denominator <= 0.0:
            continue

        eta = (numerator * numerator) / denominator
        candidates.append((split, eta))

    if not candidates:
        return None

    eta_max = max(eta for _, eta in candidates)
    lower_bound = eta_max - 1e-12

    for split, eta in candidates:
        if eta >= lower_bound:
            return split, eta

    return candidates[0]


def _compute(data):
    if not isinstance(data, dict):
        raise ValueError

    edges_input = data.get("bin_edges")
    if not isinstance(edges_input, list) or len(edges_input) < 2:
        raise ValueError

    bin_count = len(edges_input) - 1
    edges = []
    for edge in edges_input:
        edge_float = _finite_float(edge)
        if edge_float is None:
            raise ValueError
        edges.append(edge_float)

    for i in range(bin_count):
        if not (edges[i] < edges[i + 1]):
            raise ValueError

    centers = [
        (edges[i] + edges[i + 1]) / 2.0
        for i in range(bin_count)
    ]

    cutoff = _finite_float(data.get("bmax_cutoff"))
    if cutoff is None or not (0.0 < cutoff < 1.0):
        raise ValueError

    threshold_range = data.get("threshold_range")
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        raise ValueError

    lo = _finite_float(threshold_range[0])
    hi = _finite_float(threshold_range[1])
    if lo is None or hi is None or lo > hi:
        raise ValueError

    tiles = data.get("tiles")
    if not isinstance(tiles, list) or len(tiles) == 0:
        raise ValueError

    tile_bmax = []
    selected_tiles = []
    pooled = [0.0] * bin_count

    for tile_index, tile in enumerate(tiles):
        if not isinstance(tile, dict):
            raise ValueError

        counts_input = tile.get("counts")
        if not isinstance(counts_input, list) or len(counts_input) != bin_count:
            raise ValueError

        counts = []
        for count in counts_input:
            count_float = _finite_float(count)
            if count_float is None or count_float < 0.0:
                raise ValueError
            counts.append(count_float)

        valid_pixels = tile.get("valid_pixels")
        tile_pixels = tile.get("tile_pixels")

        if not isinstance(valid_pixels, int) or isinstance(valid_pixels, bool):
            raise ValueError
        if not isinstance(tile_pixels, int) or isinstance(tile_pixels, bool):
            raise ValueError

        if tile_pixels <= 0:
            raise ValueError
        if valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError

        if 2 * valid_pixels >= tile_pixels:
            bmax = _bmax(counts, centers, edges, lo, hi)
        else:
            bmax = None

        tile_bmax.append(bmax)

        if bmax is not None and bmax > cutoff:
            selected_tiles.append(tile_index)
            for i in range(bin_count):
                pooled[i] += counts[i]

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    otsu_result = _otsu_split(pooled, centers, edges, lo, hi)
    if otsu_result is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    split_index, criterion = otsu_result

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(split_index),
        "threshold": float(edges[split_index + 1]),
        "criterion": float(criterion),
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = _compute(data)
    except Exception:
        result = _invalid_result()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
