import json
from pathlib import Path

import numpy as np


FIELDS = (
    "status", "tile_bmax", "selected_tiles",
    "split_index", "threshold", "criterion"
)


def invalid_result():
    result = dict.fromkeys(FIELDS)
    result["status"] = "INVALID_INPUT"
    return result


def numeric_array(values):
    if not isinstance(values, list):
        raise ValueError("Expected a list")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           for v in values):
        raise ValueError("Expected numeric entries")
    array = np.asarray(values, dtype=np.longdouble)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError("Expected finite numeric entries")
    return array


def validate(data):
    edges = numeric_array(data["bin_edges"])
    if len(edges) < 2 or not np.all(edges[1:] > edges[:-1]):
        raise ValueError("Invalid bin edges")

    tiles = data["tiles"]
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")

    bins = len(edges) - 1
    counts_list = []
    for tile in tiles:
        counts = numeric_array(tile["counts"])
        if len(counts) != bins or np.any(counts < 0):
            raise ValueError("Invalid counts")
        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if (type(valid) is not int or type(total) is not int
                or total <= 0 or valid < 0 or valid > total):
            raise ValueError("Invalid pixel counts")
        counts_list.append(counts)

    cutoff = data["bmax_cutoff"]
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise ValueError("Invalid cutoff")
    cutoff = np.longdouble(cutoff)
    if not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")

    limits = data["threshold_range"]
    if not isinstance(limits, list) or len(limits) != 2:
        raise ValueError("Invalid threshold range")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           for v in limits):
        raise ValueError("Invalid threshold range")
    lo, hi = map(np.longdouble, limits)
    if np.isnan(lo) or np.isnan(hi) or lo > hi:
        raise ValueError("Invalid threshold range")

    return edges, tiles, counts_list, cutoff, lo, hi


def split_scores(counts, coordinates, candidates):
    """Return the defined candidate indices and their normalized variances."""
    if len(candidates) == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    # Scaling counts and coordinates does not change eta, and avoids
    # overflow in sums, products, and squared distances.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=np.longdouble)
    mean = np.sum(weights * coordinates, dtype=np.longdouble) / total
    variance = np.sum(
        weights * (coordinates - mean) ** 2, dtype=np.longdouble
    ) / total

    left_counts = np.cumsum(weights, dtype=np.longdouble)
    right_counts = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
    moments = weights * coordinates
    left_moments = np.cumsum(moments, dtype=np.longdouble)
    right_moments = np.cumsum(moments[::-1], dtype=np.longdouble)[::-1]

    c0 = left_counts[candidates]
    c1 = right_counts[candidates + 1]
    defined = (c0 > 0) & (c1 > 0)
    indices = candidates[defined]
    if len(indices) == 0:
        return None

    c0 = c0[defined]
    c1 = c1[defined]
    m0 = left_moments[indices] / c0
    m1 = right_moments[indices + 1] / c1
    scores = (c0 / total) * (c1 / total) * (m0 - m1) ** 2 / variance
    scores = np.clip(scores, np.longdouble(0), np.longdouble(1))
    return indices, scores


def solve(data):
    try:
        edges, tiles, counts_list, cutoff, lo, hi = validate(data)
    except (KeyError, TypeError, ValueError, OverflowError):
        return invalid_result()

    centers = edges[:-1] / 2 + edges[1:] / 2
    coordinates = centers - centers[0]
    if len(centers) > 1:
        coordinates /= coordinates[-1]

    candidates = np.flatnonzero(
        (edges[1:-1] >= lo) & (edges[1:-1] <= hi)
    )

    tile_bmax = []
    selected = []
    pooled = np.zeros(len(centers), dtype=np.longdouble)

    for index, (tile, counts) in enumerate(zip(tiles, counts_list)):
        scores = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            scores = split_scores(counts, coordinates, candidates)

        if scores is None:
            tile_bmax.append(None)
            continue

        bmax = np.max(scores[1])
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

    indices, scores = split_scores(pooled, coordinates, candidates)
    maximum = np.max(scores)
    position = int(np.flatnonzero(
        scores >= maximum - np.longdouble("1e-12")
    )[0])
    split = int(indices[position])

    result.update(
        status="OK",
        split_index=split,
        threshold=data["bin_edges"][split + 1],
        criterion=float(scores[position]),
    )
    return result


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        result = invalid_result()
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
