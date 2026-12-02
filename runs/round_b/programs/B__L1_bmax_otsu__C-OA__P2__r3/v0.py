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


def finite_number(value):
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
    tiles = data["tiles"]
    cutoff = data["bmax_cutoff"]
    interval = data["threshold_range"]

    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid bin edges")
    if not all(finite_number(v) for v in edges):
        raise ValueError("Nonfinite bin edge")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must increase")

    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("Invalid threshold range")
    if not all(finite_number(v) for v in interval):
        raise ValueError("Invalid threshold range")
    if interval[0] > interval[1]:
        raise ValueError("Invalid threshold range")

    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")

    bins = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("Invalid tile")
        counts = tile["counts"]
        if not isinstance(counts, list) or len(counts) != bins:
            raise ValueError("Incompatible histogram length")
        if not all(finite_number(c) and c >= 0 for c in counts):
            raise ValueError("Invalid count")

        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if (
            isinstance(valid, bool)
            or isinstance(total, bool)
            or not isinstance(valid, int)
            or not isinstance(total, int)
            or total <= 0
            or valid < 0
            or valid > total
        ):
            raise ValueError("Invalid pixel counts")


def split_criteria(counts, centres, candidates):
    """Return defined candidate indices and their normalized variances."""
    if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    # Scaling the weights does not change any share, mean, or criterion.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=np.longdouble)
    mean = np.sum(weights * centres, dtype=np.longdouble) / total
    variance = np.sum(
        weights * (centres - mean) ** 2, dtype=np.longdouble
    ) / total

    left_weights = np.cumsum(weights, dtype=np.longdouble)
    right_weights = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
    moments = weights * centres
    left_moments = np.cumsum(moments, dtype=np.longdouble)
    right_moments = np.cumsum(moments[::-1], dtype=np.longdouble)[::-1]

    w0 = left_weights[candidates]
    w1 = right_weights[candidates + 1]
    defined = (w0 > 0) & (w1 > 0)
    indices = candidates[defined]
    if indices.size == 0:
        return None

    w0 = w0[defined]
    w1 = w1[defined]
    m0 = left_moments[indices] / w0
    m1 = right_moments[indices + 1] / w1
    eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance

    # The exact criterion lies in [0, 1].
    eta = np.clip(eta, np.longdouble(0), np.longdouble(1))
    return indices, eta


def solve(data):
    edges = data["bin_edges"]
    tiles = data["tiles"]
    bins = len(edges) - 1
    lo, hi = data["threshold_range"]

    candidates = np.array(
        [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi],
        dtype=np.intp,
    )

    # Use translated, scaled coordinates and extended precision. These affine
    # transformations leave normalized between-class variance unchanged.
    extended_edges = np.array(edges, dtype=np.longdouble)
    relative_edges = extended_edges - extended_edges[0]
    span = relative_edges[-1]
    centres = (
        relative_edges[:-1] / span + relative_edges[1:] / span
    ) / np.longdouble(2)

    tile_bmax = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)

    for index, tile in enumerate(tiles):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.array(tile["counts"], dtype=np.longdouble)
        evaluation = split_criteria(counts, centres, candidates)
        if evaluation is None:
            tile_bmax.append(None)
            continue

        _, criteria = evaluation
        bmax = float(np.max(criteria))
        tile_bmax.append(bmax)

        if bmax > data["bmax_cutoff"]:
            selected.append(int(index))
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

    indices, criteria = split_criteria(pooled, centres, candidates)
    maximum = np.max(criteria)
    acceptable = np.flatnonzero(
        criteria >= maximum - np.longdouble("1e-12")
    )
    position = int(acceptable[0])
    split = int(indices[position])

    result.update(
        status="OK",
        split_index=split,
        threshold=edges[split + 1],
        criterion=float(criteria[position]),
    )
    return result


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        validate(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid_result()
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
