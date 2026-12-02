import json
import math
import numpy as np


FIELDS = (
    "status", "tile_bmax", "selected_tiles",
    "split_index", "threshold", "criterion"
)


def invalid_result():
    return {key: ("INVALID_INPUT" if key == "status" else None)
            for key in FIELDS}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Expected an object")

    edges = data["bin_edges"]
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid edges")
    if any(not is_number(x) or not math.isfinite(x) for x in edges):
        raise ValueError("Invalid edge")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Edges must be strictly increasing")

    cutoff = data["bmax_cutoff"]
    if not is_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")

    interval = data["threshold_range"]
    if (not isinstance(interval, list) or len(interval) != 2
            or any(not is_number(x) or math.isnan(x) for x in interval)
            or interval[0] > interval[1]):
        raise ValueError("Invalid threshold range")

    tiles = data["tiles"]
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")

    bins = len(edges) - 1
    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("Invalid tile")
        counts = tile["counts"]
        if not isinstance(counts, list) or len(counts) != bins:
            raise ValueError("Incompatible counts")
        if any(not is_number(c) or not math.isfinite(c) or c < 0
               for c in counts):
            raise ValueError("Invalid count")
        valid = tile["valid_pixels"]
        total = tile["tile_pixels"]
        if (type(valid) is not int or type(total) is not int
                or total <= 0 or valid < 0 or valid > total):
            raise ValueError("Invalid pixel totals")


def solve(data):
    edges = data["bin_edges"]
    bins = len(edges) - 1
    lo, hi = data["threshold_range"]

    candidates = np.array(
        [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi],
        dtype=np.intp,
    )

    # Extended precision protects both very large coordinates and small
    # differences between cumulative class weights.
    numeric_edges = np.asarray(edges, dtype=np.longdouble)
    centers = numeric_edges[:-1] / 2 + numeric_edges[1:] / 2

    def scores(counts):
        if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
            return None

        weights = counts / np.max(counts)
        total = np.sum(weights, dtype=np.longdouble)

        # Translate before computing moments to avoid subtracting large
        # raw second moments.
        origin = centers[int(np.argmax(weights))]
        coordinates = centers - origin
        mean = np.sum(weights * coordinates, dtype=np.longdouble) / total
        centered = coordinates - mean
        variance = np.sum(
            weights * centered * centered, dtype=np.longdouble
        ) / total

        left_weights = np.cumsum(weights, dtype=np.longdouble)[:-1]
        right_weights = np.cumsum(
            weights[::-1], dtype=np.longdouble
        )[::-1][1:]
        left_moments = np.cumsum(
            weights * centered, dtype=np.longdouble
        )[:-1]
        right_moments = np.cumsum(
            (weights * centered)[::-1], dtype=np.longdouble
        )[::-1][1:]

        defined = (
            (left_weights[candidates] > 0)
            & (right_weights[candidates] > 0)
        )
        indices = candidates[defined]
        if indices.size == 0:
            return None

        w0 = left_weights[indices]
        w1 = right_weights[indices]
        m0 = left_moments[indices] / w0
        m1 = right_moments[indices] / w1
        eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / variance
        return indices, eta

    tile_bmax = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)
    cutoff = np.longdouble(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        counts = np.asarray(tile["counts"], dtype=np.longdouble)
        result = scores(counts)
        if result is None:
            tile_bmax.append(None)
            continue

        maximum = np.max(result[1])
        tile_bmax.append(float(maximum))
        if maximum > cutoff:
            selected.append(index)
            pooled += counts

    output = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    if selected:
        indices, eta = scores(pooled)
        maximum = np.max(eta)
        first = int(np.flatnonzero(
            eta >= maximum - np.longdouble("1e-12")
        )[0])
        split = int(indices[first])
        output.update(
            status="OK",
            split_index=split,
            threshold=edges[split + 1],
            criterion=float(eta[first]),
        )

    return output


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as handle:
            data = json.load(handle)
        validate(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid_result()
    else:
        result = solve(data)

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
