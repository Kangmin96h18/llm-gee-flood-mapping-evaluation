import json
import math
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


def finite_number(value):
    return is_number(value) and math.isfinite(value)


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Input must be an object")

    edges = data["bin_edges"]
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid bin edges")
    if not all(finite_number(v) for v in edges):
        raise ValueError("Nonfinite bin edge")
    if not all(a < b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must increase")

    bins = len(edges) - 1
    tiles = data["tiles"]
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")

    for tile in tiles:
        counts = tile["counts"]
        if not isinstance(counts, list) or len(counts) != bins:
            raise ValueError("Incompatible counts")
        if not all(finite_number(c) and c >= 0 for c in counts):
            raise ValueError("Invalid count")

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
            raise ValueError("Invalid pixel totals")

    cutoff = data["bmax_cutoff"]
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")

    limits = data["threshold_range"]
    if not isinstance(limits, list) or len(limits) != 2:
        raise ValueError("Invalid threshold range")
    if not all(is_number(v) and not math.isnan(v) for v in limits):
        raise ValueError("Invalid threshold limit")
    if limits[0] > limits[1]:
        raise ValueError("Reversed threshold range")


def split_criteria(counts, positions, candidates):
    """Return defined candidate indices and their between-class criteria."""
    if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    total = np.sum(counts, dtype=LD)
    if total == 0:
        return None

    mean = np.sum(counts * positions, dtype=LD) / total
    variance = np.sum(counts * (positions - mean) ** 2, dtype=LD) / total

    # Independent prefix and suffix sums retain small classes at either end.
    left_counts = np.cumsum(counts, dtype=LD)
    right_counts = np.cumsum(counts[::-1], dtype=LD)[::-1]
    moments = counts * positions
    left_moments = np.cumsum(moments, dtype=LD)
    right_moments = np.cumsum(moments[::-1], dtype=LD)[::-1]

    c0 = left_counts[candidates]
    c1 = right_counts[candidates + 1]
    defined = (c0 > 0) & (c1 > 0)
    indices = candidates[defined]
    if indices.size == 0:
        return None

    c0 = c0[defined]
    c1 = c1[defined]
    m0 = left_moments[indices] / c0
    m1 = right_moments[indices + 1] / c1
    eta = (c0 / total) * (c1 / total) * (m0 - m1) ** 2 / variance
    return indices, eta


def solve(data):
    validate(data)

    original_edges = data["bin_edges"]
    edges = np.asarray(original_edges, dtype=LD)
    bins = len(original_edges) - 1

    # Affine scaling of bin centres leaves every eta unchanged.
    centres = edges[:-1] / LD(2) + edges[1:] / LD(2)
    if bins > 1:
        positions = (centres - centres[0]) / (centres[-1] - centres[0])
    else:
        positions = np.zeros(1, dtype=LD)

    lo, hi = data["threshold_range"]
    candidates = np.asarray(
        [
            s
            for s in range(bins - 1)
            if lo <= original_edges[s + 1] <= hi
        ],
        dtype=np.intp,
    )

    tile_bmax = []
    selected = []
    pooled = np.zeros(bins, dtype=LD)
    cutoff = LD(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=LD)
        evaluated = split_criteria(counts, positions, candidates)
        if evaluated is None:
            tile_bmax.append(None)
            continue

        maximum = np.max(evaluated[1])
        tile_bmax.append(float(maximum))
        if maximum > cutoff:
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

    indices, eta = split_criteria(pooled, positions, candidates)
    maximum = np.max(eta)
    chosen_position = int(np.flatnonzero(eta >= maximum - LD("1e-12"))[0])
    split = int(indices[chosen_position])

    result.update(
        status="OK",
        split_index=split,
        threshold=original_edges[split + 1],
        criterion=float(eta[chosen_position]),
    )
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
