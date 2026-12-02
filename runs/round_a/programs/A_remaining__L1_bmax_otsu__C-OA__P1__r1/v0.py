import json
import math
import numpy as np


FIELDS = (
    "status", "tile_bmax", "selected_tiles",
    "split_index", "threshold", "criterion"
)


def invalid_result():
    result = dict.fromkeys(FIELDS)
    result["status"] = "INVALID_INPUT"
    return result


def is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def solve(data):
    if not isinstance(data, dict):
        raise ValueError("Input must be an object")

    edges_input = data["bin_edges"]
    tiles = data["tiles"]
    cutoff = data["bmax_cutoff"]
    threshold_range = data["threshold_range"]

    if not isinstance(edges_input, list) or len(edges_input) < 2:
        raise ValueError("Invalid edges")
    if not all(is_number(v) for v in edges_input):
        raise ValueError("Invalid edges")
    if any(a >= b for a, b in zip(edges_input, edges_input[1:])):
        raise ValueError("Edges must increase")
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")
    if not is_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")
    if (
        not isinstance(threshold_range, list)
        or len(threshold_range) != 2
        or not all(is_number(v) for v in threshold_range)
        or threshold_range[0] > threshold_range[1]
    ):
        raise ValueError("Invalid threshold range")

    bins = len(edges_input) - 1
    histograms = []
    eligibility = []

    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("Invalid tile")
        counts = tile["counts"]
        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]

        if (
            not isinstance(counts, list)
            or len(counts) != bins
            or not all(is_number(v) and v >= 0 for v in counts)
        ):
            raise ValueError("Invalid counts")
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

        histograms.append(np.asarray(counts, dtype=np.longdouble))
        eligibility.append(2 * valid >= total)

    edges = np.asarray(edges_input, dtype=np.longdouble)
    centers = edges[:-1] / 2 + edges[1:] / 2
    lo, hi = threshold_range
    candidates = np.asarray(
        [
            s for s in range(bins - 1)
            if lo <= edges_input[s + 1] <= hi
        ],
        dtype=np.intp,
    )

    def evaluate(counts):
        """Return defined candidate indices and their normalized variances."""
        occupied = np.flatnonzero(counts > 0)
        if occupied.size < 2 or candidates.size == 0:
            return None

        # Rescaling counts and coordinates leaves eta unchanged.
        weights = counts / np.max(counts)
        weights /= np.sum(weights, dtype=np.longdouble)

        first = int(occupied[0])
        last = int(occupied[-1])
        x = np.zeros(bins, dtype=np.longdouble)
        span = centers[last] - centers[first]
        x[first:last + 1] = (
            centers[first:last + 1] - centers[first]
        ) / span

        mean = np.sum(weights * x, dtype=np.longdouble)
        variance = np.sum(
            weights * (x - mean) ** 2, dtype=np.longdouble
        )

        left_weight = np.cumsum(weights, dtype=np.longdouble)
        right_weight = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
        weighted_x = weights * x
        left_moment = np.cumsum(weighted_x, dtype=np.longdouble)
        right_moment = np.cumsum(
            weighted_x[::-1], dtype=np.longdouble
        )[::-1]

        p0 = left_weight[candidates]
        p1 = right_weight[candidates + 1]
        defined = (p0 > 0) & (p1 > 0)
        indices = candidates[defined]
        if indices.size == 0:
            return None

        p0 = p0[defined]
        p1 = p1[defined]
        m0 = left_moment[indices] / p0
        m1 = right_moment[indices + 1] / p1
        eta = p0 * p1 * (m0 - m1) ** 2 / variance
        return indices, eta

    tile_bmax = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)

    for index, (counts, eligible) in enumerate(zip(histograms, eligibility)):
        evaluation = evaluate(counts) if eligible else None
        if evaluation is None:
            tile_bmax.append(None)
            continue

        maximum = np.max(evaluation[1])
        tile_bmax.append(float(maximum))
        if maximum > np.longdouble(cutoff):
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
        indices, eta = evaluate(pooled)
        maximum = np.max(eta)
        qualifying = np.flatnonzero(
            eta >= maximum - np.longdouble("1e-12")
        )
        position = int(qualifying[0])
        split = int(indices[position])
        result.update(
            status="OK",
            split_index=split,
            threshold=edges_input[split + 1],
            criterion=float(eta[position]),
        )

    return result


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as handle:
            data = json.load(handle)
        result = solve(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid_result()

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
