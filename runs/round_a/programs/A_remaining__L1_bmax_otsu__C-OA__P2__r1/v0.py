import json
from pathlib import Path

import numpy as np


LD = np.longdouble


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Expected an object")

    raw_edges = data["bin_edges"]
    if not isinstance(raw_edges, list) or len(raw_edges) < 2:
        raise ValueError("Invalid bin edges")
    if not all(is_number(v) for v in raw_edges):
        raise ValueError("Invalid bin edges")

    edges = np.asarray(raw_edges, dtype=LD)
    if not np.all(np.isfinite(edges)) or not np.all(edges[1:] > edges[:-1]):
        raise ValueError("Invalid bin edges")

    cutoff = data["bmax_cutoff"]
    if not is_number(cutoff) or not np.isfinite(LD(cutoff)):
        raise ValueError("Invalid cutoff")
    cutoff = LD(cutoff)
    if not LD(0) < cutoff < LD(1):
        raise ValueError("Invalid cutoff")

    limits = data["threshold_range"]
    if (
        not isinstance(limits, list)
        or len(limits) != 2
        or not all(is_number(v) for v in limits)
    ):
        raise ValueError("Invalid threshold range")
    lo, hi = map(LD, limits)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
        raise ValueError("Invalid threshold range")

    raw_tiles = data["tiles"]
    if not isinstance(raw_tiles, list) or not raw_tiles:
        raise ValueError("Invalid tiles")

    bins = len(edges) - 1
    tiles = []
    for tile in raw_tiles:
        if not isinstance(tile, dict):
            raise ValueError("Invalid tile")
        raw_counts = tile["counts"]
        if (
            not isinstance(raw_counts, list)
            or len(raw_counts) != bins
            or not all(is_number(v) for v in raw_counts)
        ):
            raise ValueError("Invalid counts")
        counts = np.asarray(raw_counts, dtype=LD)
        if not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError("Invalid counts")

        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if (
            not isinstance(valid, int)
            or isinstance(valid, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or total <= 0
            or valid < 0
            or valid > total
        ):
            raise ValueError("Invalid pixel counts")
        tiles.append((counts, valid, total))

    candidates = np.flatnonzero(
        (edges[1:-1] >= lo) & (edges[1:-1] <= hi)
    )
    return raw_edges, edges, tiles, cutoff, candidates


def split_criteria(counts, centers, candidates):
    """Return defined candidate indices and their normalized variances."""
    positive = np.flatnonzero(counts > 0)
    if len(positive) < 2 or len(candidates) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=LD)

    # Translation and scaling preserve eta. Extended precision and explicit
    # suffix sums avoid overflow and cancellation in small trailing classes.
    first, last = int(positive[0]), int(positive[-1])
    coordinates = (centers - centers[first]) / (centers[last] - centers[first])
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=LD)

    weighted_coordinates = weights * coordinates
    mean = np.sum(weighted_coordinates, dtype=LD) / total
    variance = np.sum(weights * (coordinates - mean) ** 2, dtype=LD) / total

    left_weight = np.cumsum(weights, dtype=LD)
    right_weight = np.cumsum(weights[::-1], dtype=LD)[::-1]
    left_moment = np.cumsum(weighted_coordinates, dtype=LD)
    right_moment = np.cumsum(weighted_coordinates[::-1], dtype=LD)[::-1]

    w0 = left_weight[candidates]
    w1 = right_weight[candidates + 1]
    defined = (w0 > 0) & (w1 > 0)
    indices = candidates[defined]
    if len(indices) == 0:
        return indices, np.empty(0, dtype=LD)

    w0 = w0[defined]
    w1 = w1[defined]
    m0 = left_moment[indices] / w0
    m1 = right_moment[indices + 1] / w1
    eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance
    return indices, eta


def solve(data):
    raw_edges, edges, tiles, cutoff, candidates = validate(data)
    centers = edges[:-1] / LD(2) + edges[1:] / LD(2)

    tile_bmax = []
    selected = []
    pooled = np.zeros(len(centers), dtype=LD)

    for index, (counts, valid, total) in enumerate(tiles):
        if 2 * valid < total:
            tile_bmax.append(None)
            continue

        _, criteria = split_criteria(counts, centers, candidates)
        if len(criteria) == 0:
            tile_bmax.append(None)
            continue

        bmax = np.max(criteria)
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(index)
            pooled += counts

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

    indices, criteria = split_criteria(pooled, centers, candidates)
    maximum = np.max(criteria)
    position = int(np.flatnonzero(criteria >= maximum - LD("1e-12"))[0])
    split = int(indices[position])

    result.update({
        "status": "OK",
        "split_index": split,
        "threshold": raw_edges[split + 1],
        "criterion": float(criteria[position]),
    })
    return result


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid_result()

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
