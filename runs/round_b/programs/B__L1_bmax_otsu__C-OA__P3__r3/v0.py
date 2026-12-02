import json
import math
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


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate(data):
    edges = data["bin_edges"]
    tiles = data["tiles"]
    cutoff = data["bmax_cutoff"]
    limits = data["threshold_range"]

    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid edges")
    if not all(finite_number(x) for x in edges):
        raise ValueError("Invalid edge")
    if not all(a < b for a, b in zip(edges, edges[1:])):
        raise ValueError("Edges are not increasing")
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")
    if (
        not isinstance(limits, list)
        or len(limits) != 2
        or not all(finite_number(x) for x in limits)
        or limits[0] > limits[1]
    ):
        raise ValueError("Invalid threshold range")
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")

    bins = len(edges) - 1
    for tile in tiles:
        counts = tile["counts"]
        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if not isinstance(counts, list) or len(counts) != bins:
            raise ValueError("Invalid counts length")
        if not all(finite_number(c) and c >= 0 for c in counts):
            raise ValueError("Invalid count")
        if (
            type(valid) is not int
            or type(total) is not int
            or total <= 0
            or not 0 <= valid <= total
        ):
            raise ValueError("Invalid pixel counts")


def split_scores(counts, centres, candidates):
    """Return defined candidate indices and their normalized variances."""
    if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    # Scaling weights does not change any probabilities or variances.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=np.longdouble)
    mean = np.sum(weights * centres, dtype=np.longdouble) / total
    variance = (
        np.sum(weights * (centres - mean) ** 2, dtype=np.longdouble)
        / total
    )

    left_counts = np.cumsum(weights, dtype=np.longdouble)
    right_counts = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
    moments = weights * centres
    left_moments = np.cumsum(moments, dtype=np.longdouble)
    right_moments = np.cumsum(moments[::-1], dtype=np.longdouble)[::-1]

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
    scores = (c0 / total) * (c1 / total) * (m0 - m1) ** 2 / variance
    scores = np.clip(scores, np.longdouble(0), np.longdouble(1))
    return indices, scores


def solve(data):
    validate(data)
    edges = data["bin_edges"]
    extended_edges = np.asarray(edges, dtype=np.longdouble)
    centres = extended_edges[:-1] / 2 + extended_edges[1:] / 2

    # Affine scaling leaves eta unchanged and avoids large squared values.
    span = centres[-1] - centres[0]
    if span > 0:
        centres = (centres - centres[0]) / span
    else:
        centres = np.zeros_like(centres)

    lo, hi = data["threshold_range"]
    candidates = np.asarray(
        [s for s in range(len(edges) - 2)
         if lo <= edges[s + 1] <= hi],
        dtype=np.intp,
    )

    pooled = np.zeros(len(edges) - 1, dtype=np.longdouble)
    tile_bmax = []
    selected = []
    cutoff = np.longdouble(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=np.longdouble)
        scored = split_scores(counts, centres, candidates)
        if scored is None:
            tile_bmax.append(None)
            continue

        maximum = np.max(scored[1])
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

    indices, scores = split_scores(pooled, centres, candidates)
    maximum = np.max(scores)
    position = int(np.flatnonzero(
        scores >= maximum - np.longdouble("1e-12")
    )[0])
    split = int(indices[position])
    result.update(
        status="OK",
        split_index=split,
        threshold=edges[split + 1],
        criterion=float(scores[position]),
    )
    return result


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid_result()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
