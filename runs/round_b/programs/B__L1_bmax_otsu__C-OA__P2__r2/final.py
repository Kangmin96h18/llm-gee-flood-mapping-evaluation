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
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate(data):
    if not isinstance(data, dict):
        return False

    edges = data.get("bin_edges")
    tiles = data.get("tiles")
    bounds = data.get("threshold_range")
    cutoff = data.get("bmax_cutoff")

    if not isinstance(edges, list) or len(edges) < 2:
        return False
    if not all(is_number(v) for v in edges):
        return False
    if any(a >= b for a, b in zip(edges, edges[1:])):
        return False
    if not isinstance(tiles, list) or not tiles:
        return False
    if not isinstance(bounds, list) or len(bounds) != 2:
        return False
    if not all(is_number(v) for v in bounds) or bounds[0] > bounds[1]:
        return False
    if not is_number(cutoff) or not 0 < cutoff < 1:
        return False

    bin_count = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        counts = tile.get("counts")
        valid = tile.get("valid_pixels")
        total = tile.get("tile_pixels")
        if not isinstance(counts, list) or len(counts) != bin_count:
            return False
        if not all(is_number(v) and v >= 0 for v in counts):
            return False
        if (
            not isinstance(valid, int)
            or isinstance(valid, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or total <= 0
            or valid < 0
            or valid > total
        ):
            return False
    return True


def split_scores(counts, coordinates, candidates):
    """Return defined candidate indices and their normalized variances."""
    empty_indices = np.empty(0, dtype=np.int64)
    empty_values = np.empty(0, dtype=LD)

    if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
        return empty_indices, empty_values

    # Scaling counts does not change any normalized statistic.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=LD)
    mean = np.sum(weights * coordinates, dtype=LD) / total
    variance = np.sum(
        weights * (coordinates - mean) ** 2, dtype=LD
    ) / total

    # Separate forward and reverse sums avoid losing a small right class
    # through subtraction from the whole-histogram total.
    left_counts = np.cumsum(weights, dtype=LD)
    right_counts = np.cumsum(weights[::-1], dtype=LD)[::-1]
    weighted_coordinates = weights * coordinates
    left_moments = np.cumsum(weighted_coordinates, dtype=LD)
    right_moments = np.cumsum(weighted_coordinates[::-1], dtype=LD)[::-1]

    left = left_counts[candidates]
    right = right_counts[candidates + 1]
    defined = (left > 0) & (right > 0)
    indices = candidates[defined]
    if indices.size == 0:
        return empty_indices, empty_values

    left = left[defined]
    right = right[defined]
    mean_left = left_moments[indices] / left
    mean_right = right_moments[indices + 1] / right

    scores = (
        (left / total)
        * (right / total)
        * (mean_left - mean_right) ** 2
        / variance
    )
    # The exact statistic is in [0, 1].
    scores = np.clip(scores, LD(0), LD(1))
    return indices, scores


def solve(data):
    edges_original = data["bin_edges"]
    edges = np.asarray(edges_original, dtype=LD)
    bin_count = len(edges_original) - 1

    # An affine transformation of bin centres leaves eta unchanged.
    # Extended precision also prevents intermediate overflow for finite
    # double-precision input edges.
    centres = edges[:-1] / LD(2) + edges[1:] / LD(2)
    if bin_count > 1:
        coordinates = (centres - centres[0]) / (centres[-1] - centres[0])
    else:
        coordinates = np.zeros(1, dtype=LD)

    lo, hi = data["threshold_range"]
    candidates = np.asarray(
        [
            s
            for s in range(bin_count - 1)
            if lo <= edges_original[s + 1] <= hi
        ],
        dtype=np.int64,
    )

    tile_bmax = []
    selected = []
    pooled = np.zeros(bin_count, dtype=LD)
    cutoff = LD(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=LD)
        _, scores = split_scores(counts, coordinates, candidates)
        if scores.size == 0:
            tile_bmax.append(None)
            continue

        maximum = np.max(scores)
        tile_bmax.append(float(maximum))
        if maximum > cutoff:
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
    chosen_position = int(np.flatnonzero(scores >= maximum - LD("1e-12"))[0])
    split = int(indices[chosen_position])

    result.update(
        status="OK",
        split_index=split,
        threshold=edges_original[split + 1],
        criterion=float(scores[chosen_position]),
    )
    return result


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        valid = validate(data)
    except (ValueError, TypeError, OverflowError):
        valid = False

    result = solve(data) if valid else invalid_result()
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
