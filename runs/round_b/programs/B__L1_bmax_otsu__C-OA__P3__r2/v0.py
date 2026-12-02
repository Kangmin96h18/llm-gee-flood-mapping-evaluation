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
    if not isinstance(data, dict):
        raise ValueError("Expected an object")

    edges = data["bin_edges"]
    tiles = data["tiles"]
    cutoff = data["bmax_cutoff"]
    bounds = data["threshold_range"]

    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid bin edges")
    if not all(finite_number(x) for x in edges):
        raise ValueError("Invalid bin edge")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must increase")

    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or not all(finite_number(x) for x in bounds)
        or bounds[0] > bounds[1]
    ):
        raise ValueError("Invalid threshold range")

    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")

    bins = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("Invalid tile")
        counts = tile["counts"]
        if not isinstance(counts, list) or len(counts) != bins:
            raise ValueError("Incompatible count length")
        if not all(finite_number(x) and x >= 0 for x in counts):
            raise ValueError("Invalid count")
        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if (
            not isinstance(valid, int)
            or isinstance(valid, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or total <= 0
            or not 0 <= valid <= total
        ):
            raise ValueError("Invalid pixel counts")


def split_scores(counts, coordinates, candidates):
    """Return defined candidate indices and their normalized variances."""
    if len(candidates) == 0 or np.count_nonzero(counts > 0) < 2:
        return None

    # Scaling counts and coordinates leaves eta unchanged and avoids overflow.
    weights = counts / np.max(counts)
    total = np.sum(weights, dtype=np.longdouble)
    mean = np.sum(weights * coordinates, dtype=np.longdouble) / total
    variance = (
        np.sum(weights * (coordinates - mean) ** 2, dtype=np.longdouble)
        / total
    )

    left_weight = np.cumsum(weights, dtype=np.longdouble)[:-1]
    right_weight = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1][1:]
    left_moment = np.cumsum(
        weights * coordinates, dtype=np.longdouble
    )[:-1]
    right_moment = np.cumsum(
        (weights * coordinates)[::-1], dtype=np.longdouble
    )[::-1][1:]

    defined = candidates[
        (left_weight[candidates] > 0) & (right_weight[candidates] > 0)
    ]
    if len(defined) == 0:
        return None

    w0 = left_weight[defined]
    w1 = right_weight[defined]
    m0 = left_moment[defined] / w0
    m1 = right_moment[defined] / w1
    scores = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance
    scores = np.clip(scores, np.longdouble(0), np.longdouble(1))
    return defined, scores


def solve(data):
    validate(data)

    edges = data["bin_edges"]
    bins = len(edges) - 1
    extended_edges = np.asarray(edges, dtype=np.longdouble)
    centers = extended_edges[:-1] / 2 + extended_edges[1:] / 2
    if bins > 1:
        coordinates = (centers - centers[0]) / (centers[-1] - centers[0])
    else:
        coordinates = np.zeros(1, dtype=np.longdouble)

    lo, hi = data["threshold_range"]
    candidates = np.asarray(
        [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi],
        dtype=np.intp,
    )

    bmax_values = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)
    cutoff = np.longdouble(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            bmax_values.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=np.longdouble)
        result = split_scores(counts, coordinates, candidates)
        if result is None:
            bmax_values.append(None)
            continue

        _, scores = result
        bmax = np.max(scores)
        bmax_values.append(float(bmax))
        if bmax > cutoff:
            selected.append(index)
            pooled += counts

    output = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": bmax_values,
        "selected_tiles": selected,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not selected:
        return output

    indices, scores = split_scores(pooled, coordinates, candidates)
    maximum = np.max(scores)
    first = int(np.flatnonzero(
        scores >= maximum - np.longdouble("1e-12")
    )[0])
    split = int(indices[first])

    output.update({
        "status": "OK",
        "split_index": split,
        "threshold": edges[split + 1],
        "criterion": float(scores[first]),
    })
    return output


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
