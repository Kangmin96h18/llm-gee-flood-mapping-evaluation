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


def finite_number(value):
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
    limits = data.get("threshold_range")
    cutoff = data.get("bmax_cutoff")

    if not isinstance(edges, list) or len(edges) < 2:
        return False
    if not all(finite_number(v) for v in edges):
        return False
    if any(a >= b for a, b in zip(edges, edges[1:])):
        return False
    if not isinstance(tiles, list) or not tiles:
        return False
    if not isinstance(limits, list) or len(limits) != 2:
        return False
    if not all(finite_number(v) for v in limits):
        return False
    if limits[0] > limits[1]:
        return False
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        return False

    bins = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        counts = tile.get("counts")
        if not isinstance(counts, list) or len(counts) != bins:
            return False
        if not all(finite_number(v) and v >= 0 for v in counts):
            return False
        valid = tile.get("valid_pixels")
        total = tile.get("tile_pixels")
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


def calculate_scores(counts, centres, candidates):
    """Return defined split indices and their normalized variances."""
    if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    # Rescaling counts and coordinates does not change eta.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=LD)
    mean = np.sum(weights * centres, dtype=LD) / total
    variance = np.sum(weights * (centres - mean) ** 2, dtype=LD) / total

    left_counts = np.cumsum(weights, dtype=LD)
    right_counts = np.cumsum(weights[::-1], dtype=LD)[::-1]
    left_moments = np.cumsum(weights * centres, dtype=LD)
    right_moments = np.cumsum((weights * centres)[::-1], dtype=LD)[::-1]

    c0 = left_counts[candidates]
    c1 = right_counts[candidates + 1]
    defined = (c0 > 0) & (c1 > 0)
    splits = candidates[defined]
    if splits.size == 0:
        return None

    c0 = c0[defined]
    c1 = c1[defined]
    m0 = left_moments[splits] / c0
    m1 = right_moments[splits + 1] / c1
    scores = (c0 / total) * (c1 / total) * (m0 - m1) ** 2 / variance
    scores = np.clip(scores, LD(0), LD(1))
    return splits, scores


def solve(data):
    edges_raw = data["bin_edges"]
    edges = np.asarray(edges_raw, dtype=LD)
    centres = edges[:-1] / LD(2) + edges[1:] / LD(2)
    if centres.size > 1:
        centres = centres - centres[0]
        centres = centres / centres[-1]
    else:
        centres = np.zeros(1, dtype=LD)

    lo, hi = data["threshold_range"]
    candidates = np.flatnonzero(
        (edges[1:-1] >= LD(lo)) & (edges[1:-1] <= LD(hi))
    )
    cutoff = LD(data["bmax_cutoff"])
    tile_bmax = []
    selected = []
    selected_counts = []

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=LD)
        scored = calculate_scores(counts, centres, candidates)
        if scored is None:
            tile_bmax.append(None)
            continue

        maximum = np.max(scored[1])
        tile_bmax.append(float(maximum))
        if maximum > cutoff:
            selected.append(index)
            selected_counts.append(counts)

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

    # Use a common scale to preserve relative contributions while avoiding
    # overflow when many large-count histograms are pooled.
    scale = max(np.max(counts) for counts in selected_counts)
    pooled = np.zeros(len(centres), dtype=LD)
    for counts in selected_counts:
        pooled += counts / scale

    splits, scores = calculate_scores(pooled, centres, candidates)
    maximum = np.max(scores)
    chosen_position = int(np.flatnonzero(scores >= maximum - LD("1e-12"))[0])
    split = int(splits[chosen_position])

    result.update({
        "status": "OK",
        "split_index": split,
        "threshold": edges_raw[split + 1],
        "criterion": float(scores[chosen_position]),
    })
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
