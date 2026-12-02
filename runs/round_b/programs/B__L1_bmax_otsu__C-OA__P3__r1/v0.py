import json
import math
from pathlib import Path

import numpy as np


FIELDS = (
    "status", "tile_bmax", "selected_tiles",
    "split_index", "threshold", "criterion"
)


def invalid_result():
    return {key: "INVALID_INPUT" if key == "status" else None
            for key in FIELDS}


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
    bounds = data.get("threshold_range")
    cutoff = data.get("bmax_cutoff")

    if not isinstance(edges, list) or len(edges) < 2:
        return False
    if not all(finite_number(v) for v in edges):
        return False
    if any(a >= b for a, b in zip(edges, edges[1:])):
        return False
    if not isinstance(bounds, list) or len(bounds) != 2:
        return False
    if not all(finite_number(v) for v in bounds) or bounds[0] > bounds[1]:
        return False
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        return False
    if not isinstance(tiles, list) or not tiles:
        return False

    bins = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        counts = tile.get("counts")
        valid = tile.get("valid_pixels")
        total = tile.get("tile_pixels")
        if not isinstance(counts, list) or len(counts) != bins:
            return False
        if not all(finite_number(c) and c >= 0 for c in counts):
            return False
        if type(valid) is not int or type(total) is not int:
            return False
        if total <= 0 or valid < 0 or valid > total:
            return False
    return True


def split_scores(counts, centres, candidates):
    """Return defined split indices and their normalized variances."""
    if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
        return candidates[:0], np.empty(0, dtype=np.longdouble)

    # Scaling counts and coordinates does not change eta.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=np.longdouble)
    moments = weights * centres
    mean = np.sum(moments, dtype=np.longdouble) / total
    variance = np.sum(
        weights * (centres - mean) ** 2, dtype=np.longdouble
    ) / total

    left_counts = np.cumsum(weights, dtype=np.longdouble)
    right_counts = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
    left_moments = np.cumsum(moments, dtype=np.longdouble)
    right_moments = np.cumsum(moments[::-1], dtype=np.longdouble)[::-1]

    a = left_counts[candidates]
    b = right_counts[candidates + 1]
    defined = (a > 0) & (b > 0)
    indices = candidates[defined]
    a = a[defined]
    b = b[defined]
    if indices.size == 0:
        return indices, np.empty(0, dtype=np.longdouble)

    mean0 = left_moments[indices] / a
    mean1 = right_moments[indices + 1] / b
    scores = (a / total) * (b / total) * (mean0 - mean1) ** 2 / variance
    scores = np.clip(scores, np.longdouble(0), np.longdouble(1))
    return indices, scores


def solve(data):
    edges = data["bin_edges"]
    bins = len(edges) - 1
    numeric_edges = np.asarray(edges, dtype=np.longdouble)

    # Long-double arithmetic avoids overflowing when computing bin centres.
    centres = numeric_edges[:-1] / 2 + numeric_edges[1:] / 2
    if bins > 1:
        centres = centres - centres[0]
        centres = centres / centres[-1]
    else:
        centres = np.zeros(1, dtype=np.longdouble)

    lo, hi = data["threshold_range"]
    candidates = np.asarray(
        [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi],
        dtype=np.intp,
    )

    tile_bmax = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)
    cutoff = np.longdouble(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=np.longdouble)
        _, scores = split_scores(counts, centres, candidates)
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

    if selected:
        indices, scores = split_scores(pooled, centres, candidates)
        maximum = np.max(scores)
        position = int(np.flatnonzero(
            scores >= maximum - np.longdouble("1e-12")
        )[0])
        split = int(indices[position])
        result.update({
            "status": "OK",
            "split_index": split,
            "threshold": edges[split + 1],
            "criterion": float(scores[position]),
        })

    return result


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data) if validate(data) else invalid_result()
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError):
        result = invalid_result()

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
