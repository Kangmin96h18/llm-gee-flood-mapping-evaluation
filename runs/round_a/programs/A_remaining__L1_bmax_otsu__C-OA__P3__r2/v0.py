import json
import math
from pathlib import Path

import numpy as np


FIELDS = (
    "status",
    "tile_bmax",
    "selected_tiles",
    "split_index",
    "threshold",
    "criterion",
)


def invalid_result():
    result = dict.fromkeys(FIELDS)
    result["status"] = "INVALID_INPUT"
    return result


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Input must be an object")

    edges = data["bin_edges"]
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid bin edges")
    if not all(is_finite_number(v) for v in edges):
        raise ValueError("Non-finite bin edge")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must increase")

    bounds = data["threshold_range"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("Invalid threshold range")
    if not all(is_finite_number(v) for v in bounds):
        raise ValueError("Non-finite threshold range")
    if bounds[0] > bounds[1]:
        raise ValueError("Reversed threshold range")

    cutoff = data["bmax_cutoff"]
    if not is_finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")

    tiles = data["tiles"]
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Tiles must be nonempty")

    bins = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("Invalid tile")
        counts = tile["counts"]
        if not isinstance(counts, list) or len(counts) != bins:
            raise ValueError("Incompatible count length")
        if not all(is_finite_number(v) and v >= 0 for v in counts):
            raise ValueError("Invalid count")

        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if (
            type(valid) is not int
            or type(total) is not int
            or total <= 0
            or valid < 0
            or valid > total
        ):
            raise ValueError("Invalid pixel totals")


def split_criteria(counts, centres, candidates):
    """Return defined split indices and their normalized variances."""
    if len(candidates) == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    # Scaling the counts does not affect any probability or criterion.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=np.longdouble)
    mean = np.sum(weights * centres, dtype=np.longdouble) / total
    variance = (
        np.sum(weights * (centres - mean) ** 2, dtype=np.longdouble) / total
    )

    left_weights = np.cumsum(weights, dtype=np.longdouble)[:-1]
    right_weights = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1][1:]

    weighted_positions = weights * centres
    left_sums = np.cumsum(weighted_positions, dtype=np.longdouble)[:-1]
    right_sums = np.cumsum(
        weighted_positions[::-1], dtype=np.longdouble
    )[::-1][1:]

    defined = (
        (left_weights[candidates] > 0)
        & (right_weights[candidates] > 0)
    )
    indices = candidates[defined]
    if len(indices) == 0:
        return None

    w0 = left_weights[indices]
    w1 = right_weights[indices]
    m0 = left_sums[indices] / w0
    m1 = right_sums[indices] / w1
    values = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance

    # Remove only numerical excursions outside the mathematical bounds.
    values = np.clip(values, np.longdouble(0), np.longdouble(1))
    return indices, values


def solve(data):
    validate(data)

    original_edges = data["bin_edges"]
    edges = np.asarray(original_edges, dtype=np.longdouble)
    bins = len(edges) - 1

    # Affine normalization keeps the variance calculation well conditioned.
    # It leaves every normalized between-class variance unchanged.
    normalized_edges = (edges - edges[0]) / (edges[-1] - edges[0])
    centres = (normalized_edges[:-1] + normalized_edges[1:]) / 2

    lo, hi = data["threshold_range"]
    candidates = np.asarray(
        [
            s
            for s in range(bins - 1)
            if lo <= original_edges[s + 1] <= hi
        ],
        dtype=np.intp,
    )

    cutoff = np.longdouble(data["bmax_cutoff"])
    tile_bmax = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=np.longdouble)
        criteria = split_criteria(counts, centres, candidates)
        if criteria is None:
            tile_bmax.append(None)
            continue

        bmax = np.max(criteria[1])
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(index)
            pooled += counts

    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    indices, values = split_criteria(pooled, centres, candidates)
    maximum = np.max(values)
    tied = np.flatnonzero(values >= maximum - np.longdouble("1e-12"))
    position = int(tied[0])
    split = int(indices[position])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": split,
        "threshold": original_edges[split + 1],
        "criterion": float(values[position]),
    }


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
