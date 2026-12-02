import json
import math
import numpy as np


class InvalidInput(Exception):
    pass


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate(data):
    if not isinstance(data, dict):
        raise InvalidInput()

    edges = data.get("bin_edges")
    if not isinstance(edges, list) or len(edges) < 2:
        raise InvalidInput()
    if not all(finite_number(v) for v in edges):
        raise InvalidInput()
    if not all(a < b for a, b in zip(edges, edges[1:])):
        raise InvalidInput()

    bins = len(edges) - 1
    tiles = data.get("tiles")
    if not isinstance(tiles, list) or not tiles:
        raise InvalidInput()

    for tile in tiles:
        if not isinstance(tile, dict):
            raise InvalidInput()
        counts = tile.get("counts")
        if not isinstance(counts, list) or len(counts) != bins:
            raise InvalidInput()
        if not all(finite_number(c) and c >= 0 for c in counts):
            raise InvalidInput()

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
            raise InvalidInput()

    cutoff = data.get("bmax_cutoff")
    limits = data.get("threshold_range")
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise InvalidInput()
    if (
        not isinstance(limits, list)
        or len(limits) != 2
        or not all(finite_number(v) for v in limits)
        or limits[0] > limits[1]
    ):
        raise InvalidInput()


def solve(data):
    validate(data)

    edges = data["bin_edges"]
    bins = len(edges) - 1
    lo, hi = data["threshold_range"]
    candidates = np.array(
        [s for s in range(bins - 1) if lo <= edges[s + 1] <= hi],
        dtype=np.intp,
    )

    # Affine scaling leaves every normalized variance unchanged and keeps
    # the coordinate arithmetic well-conditioned.
    e = np.asarray(edges, dtype=np.longdouble)
    centers = e[:-1] / 2 + e[1:] / 2
    if bins >= 2:
        span = centers[-1] - centers[0]
        coordinates = (centers - centers[0]) / span
    else:
        coordinates = np.zeros(1, dtype=np.longdouble)

    def criteria(counts):
        """Return defined split indices and their normalized variances."""
        weights = np.asarray(counts, dtype=np.longdouble)
        if candidates.size == 0 or np.count_nonzero(weights > 0) < 2:
            return None

        weights = weights / np.max(weights)
        weights = weights / np.sum(weights, dtype=np.longdouble)

        mean = np.sum(weights * coordinates, dtype=np.longdouble)
        centered = coordinates - mean
        variance = np.sum(weights * centered * centered, dtype=np.longdouble)

        left_weight = np.cumsum(weights, dtype=np.longdouble)
        right_weight = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
        moments = weights * centered
        left_moment = np.cumsum(moments, dtype=np.longdouble)
        right_moment = np.cumsum(moments[::-1], dtype=np.longdouble)[::-1]

        p0 = left_weight[candidates]
        p1 = right_weight[candidates + 1]
        defined = (p0 > 0) & (p1 > 0)
        splits = candidates[defined]
        if splits.size == 0:
            return None

        p0 = p0[defined]
        p1 = p1[defined]
        difference = (
            left_moment[splits] / p0
            - right_moment[splits + 1] / p1
        )
        eta = p0 * p1 * difference * difference / variance
        eta = np.clip(eta, np.longdouble(0), np.longdouble(1))
        return splits, eta

    tile_bmax = []
    selected = []
    cutoff = np.longdouble(data["bmax_cutoff"])

    for index, tile in enumerate(data["tiles"]):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        result = criteria(tile["counts"])
        if result is None:
            tile_bmax.append(None)
            continue

        maximum = np.max(result[1])
        tile_bmax.append(float(maximum))
        if maximum > cutoff:
            selected.append(index)

    output = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not selected:
        return output

    # Use a shared scale so pooling retains the tiles' relative weights.
    scale = max(
        max(data["tiles"][index]["counts"])
        for index in selected
    )
    scale = np.longdouble(scale)
    pooled = np.zeros(bins, dtype=np.longdouble)
    for index in selected:
        pooled += (
            np.asarray(data["tiles"][index]["counts"], dtype=np.longdouble)
            / scale
        )

    splits, eta = criteria(pooled)
    maximum = np.max(eta)
    chosen_position = int(
        np.flatnonzero(eta >= maximum - np.longdouble("1e-12"))[0]
    )
    split = int(splits[chosen_position])

    output.update(
        status="OK",
        split_index=split,
        threshold=edges[split + 1],
        criterion=float(eta[chosen_position]),
    )
    return output


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as handle:
            data = json.load(handle)
        output = solve(data)
    except (InvalidInput, json.JSONDecodeError):
        output = {
            "status": "INVALID_INPUT",
            "tile_bmax": None,
            "selected_tiles": None,
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
