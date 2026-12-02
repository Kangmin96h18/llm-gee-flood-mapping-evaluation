import json
import math
from pathlib import Path


def _invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(f)


def _read_and_validate():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("input is not an object")

    required = ("bin_edges", "tiles", "bmax_cutoff", "threshold_range")
    for key in required:
        if key not in data:
            raise ValueError(f"missing field: {key}")

    edges_raw = data["bin_edges"]
    if not isinstance(edges_raw, list) or len(edges_raw) < 2:
        raise ValueError("invalid bin_edges")

    edges = []
    previous = None
    for value in edges_raw:
        if not _is_finite_number(value):
            raise ValueError("invalid bin edge")
        edge = float(value)
        if previous is not None and not (edge > previous):
            raise ValueError("bin_edges must be strictly increasing")
        edges.append(edge)
        previous = edge

    bin_count = len(edges) - 1

    cutoff_raw = data["bmax_cutoff"]
    if not _is_finite_number(cutoff_raw):
        raise ValueError("invalid bmax_cutoff")
    cutoff = float(cutoff_raw)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be between 0 and 1")

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        raise ValueError("invalid threshold_range")
    if not _is_finite_number(threshold_range[0]) or not _is_finite_number(threshold_range[1]):
        raise ValueError("invalid threshold_range")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    if lo > hi:
        raise ValueError("invalid threshold_range ordering")

    tiles_raw = data["tiles"]
    if not isinstance(tiles_raw, list) or len(tiles_raw) == 0:
        raise ValueError("tiles must be a non-empty list")

    tiles = []
    for tile_raw in tiles_raw:
        if not isinstance(tile_raw, dict):
            raise ValueError("invalid tile")
        if "counts" not in tile_raw or "valid_pixels" not in tile_raw or "tile_pixels" not in tile_raw:
            raise ValueError("missing tile field")

        counts_raw = tile_raw["counts"]
        if not isinstance(counts_raw, list) or len(counts_raw) != bin_count:
            raise ValueError("invalid counts length")

        counts = []
        for value in counts_raw:
            if not _is_finite_number(value):
                raise ValueError("invalid count")
            count = float(value)
            if count < 0.0:
                raise ValueError("negative count")
            counts.append(count)

        valid_pixels = tile_raw["valid_pixels"]
        tile_pixels = tile_raw["tile_pixels"]

        if isinstance(valid_pixels, bool) or not isinstance(valid_pixels, int):
            raise ValueError("valid_pixels must be an integer")
        if isinstance(tile_pixels, bool) or not isinstance(tile_pixels, int):
            raise ValueError("tile_pixels must be an integer")
        if tile_pixels <= 0:
            raise ValueError("tile_pixels must be positive")
        if valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid pixel counts")

        tiles.append((counts, valid_pixels, tile_pixels))

    return edges, bin_count, cutoff, lo, hi, tiles


def _histogram_definition(counts, centers):
    bin_count = len(counts)

    prefix_counts = [0.0] * bin_count
    prefix_weighted = [0.0] * bin_count

    total = 0.0
    weighted_total = 0.0
    positive_bins = 0

    for i, count in enumerate(counts):
        total += count
        weighted_total += count * centers[i]
        prefix_counts[i] = total
        prefix_weighted[i] = weighted_total
        if count > 0.0:
            positive_bins += 1

    if total <= 0.0 or positive_bins < 2:
        return None

    mean = weighted_total / total
    variance = 0.0
    for i, count in enumerate(counts):
        if count > 0.0:
            delta = centers[i] - mean
            variance += count * delta * delta
    variance /= total

    # Under the stated rule (at least two positive-count bins), the population
    # variance is mathematically positive. Valid finite edges keep it positive.
    return total, weighted_total, prefix_counts, prefix_weighted, variance


def _eta_for_split(
    split,
    total,
    weighted_total,
    prefix_counts,
    prefix_weighted,
    variance,
):
    count0 = prefix_counts[split]
    count1 = total - count0

    if count0 <= 0.0 or count1 <= 0.0:
        return None

    mean0 = prefix_weighted[split] / count0
    mean1 = (weighted_total - prefix_weighted[split]) / count1

    p0 = count0 / total
    p1 = count1 / total
    diff = mean0 - mean1

    eta = p0 * p1 * diff * diff / variance
    if not math.isfinite(eta):
        return None
    return eta


def _tile_bmax(counts, centers, edges, lo, hi):
    definition = _histogram_definition(counts, centers)
    if definition is None:
        return None

    total, weighted_total, prefix_counts, prefix_weighted, variance = definition
    bin_count = len(counts)

    best = None
    for split in range(bin_count - 1):
        threshold_edge = edges[split + 1]
        if threshold_edge < lo or threshold_edge > hi:
            continue

        eta = _eta_for_split(
            split,
            total,
            weighted_total,
            prefix_counts,
            prefix_weighted,
            variance,
        )
        if eta is None:
            continue

        if best is None or eta > best:
            best = eta

    return best


def _pooled_otsu_split(counts, centers, edges, lo, hi):
    definition = _histogram_definition(counts, centers)
    if definition is None:
        return None

    total, weighted_total, prefix_counts, prefix_weighted, variance = definition
    bin_count = len(counts)

    candidates = []
    best_eta = None

    for split in range(bin_count - 1):
        threshold_edge = edges[split + 1]
        if threshold_edge < lo or threshold_edge > hi:
            continue

        eta = _eta_for_split(
            split,
            total,
            weighted_total,
            prefix_counts,
            prefix_weighted,
            variance,
        )
        if eta is None:
            continue

        candidates.append((split, eta))
        if best_eta is None or eta > best_eta:
            best_eta = eta

    if best_eta is None:
        return None

    for split, eta in candidates:
        if eta >= best_eta - 1e-12:
            return split, float(edges[split + 1]), float(eta)

    return None


def _run():
    edges, bin_count, cutoff, lo, hi, tiles = _read_and_validate()

    centers = [
        (edges[i] + edges[i + 1]) / 2.0
        for i in range(bin_count)
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = [0.0] * bin_count

    for tile_index, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
        if 2 * valid_pixels >= tile_pixels:
            bmax = _tile_bmax(counts, centers, edges, lo, hi)
        else:
            bmax = None

        if bmax is None:
            tile_bmax.append(None)
        else:
            bmax = float(bmax)
            tile_bmax.append(bmax)

            if bmax > cutoff:
                selected_tiles.append(tile_index)
                for i, count in enumerate(counts):
                    pooled_counts[i] += count

    if not selected_tiles:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    else:
        split_result = _pooled_otsu_split(
            pooled_counts,
            centers,
            edges,
            lo,
            hi,
        )
        if split_result is None:
            raise ValueError("pooled histogram has no defined candidate split")

        split_index, threshold, criterion = split_result
        result = {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": int(split_index),
            "threshold": float(threshold),
            "criterion": float(criterion),
        }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


def main():
    try:
        _run()
    except Exception:
        Path("result.json").write_text(
            json.dumps(_invalid_result(), allow_nan=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
