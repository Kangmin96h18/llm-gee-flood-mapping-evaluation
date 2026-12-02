import json
import math
import numbers
import numpy as np


def invalid():
    return dict(status="INVALID_INPUT", tile_bmax=None, selected_tiles=None,
                split_index=None, threshold=None, criterion=None)


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Expected an object")
    edges = data["bin_edges"]
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("Invalid edges")
    def finite_number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if not all(finite_number(v) for v in edges):
        raise ValueError("Nonfinite edge")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Edges not increasing")
    bins = len(edges) - 1
    tiles = data["tiles"]
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("Invalid tiles")
    for tile in tiles:
        c = tile["counts"]
        if not isinstance(c, list) or len(c) != bins:
            raise ValueError("Invalid count length")
        if not all(finite_number(v) and v >= 0 for v in c):
            raise ValueError("Invalid count")
        vp, tp = tile["valid_pixels"], tile["tile_pixels"]
        if (not isinstance(vp, int) or isinstance(vp, bool) or
                not isinstance(tp, int) or isinstance(tp, bool) or
                tp <= 0 or vp < 0 or vp > tp):
            raise ValueError("Invalid pixel counts")
    cutoff = data["bmax_cutoff"]
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError("Invalid cutoff")
    bounds = data["threshold_range"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("Invalid threshold range")
    lo, hi = bounds
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and not math.isnan(v) for v in bounds) or lo > hi:
        raise ValueError("Invalid threshold range")


def solve(data):
    validate(data)
    edges_original = data["bin_edges"]
    edges = np.asarray(edges_original, dtype=np.longdouble)
    bins = len(edges) - 1
    centers = edges[:-1] / 2 + edges[1:] / 2
    if bins > 1:
        x = (centers - centers[0]) / (centers[-1] - centers[0])
    else:
        x = np.zeros(1, dtype=np.longdouble)
    lo, hi = data["threshold_range"]
    candidates = np.array([i for i in range(bins - 1)
                           if lo <= edges_original[i + 1] <= hi], dtype=np.intp)

    def scores(counts):
        if len(candidates) == 0 or np.count_nonzero(counts > 0) < 2:
            return None
        w = counts / np.max(counts)
        total = np.sum(w, dtype=np.longdouble)
        mean = np.sum(w * x, dtype=np.longdouble) / total
        variance = np.sum(w * (x - mean) ** 2, dtype=np.longdouble) / total
        left = np.cumsum(w, dtype=np.longdouble)[:-1][candidates]
        right = np.cumsum(w[::-1], dtype=np.longdouble)[::-1][1:][candidates]
        moment = w * x
        left_m = np.cumsum(moment, dtype=np.longdouble)[:-1][candidates]
        right_m = np.cumsum(moment[::-1], dtype=np.longdouble)[::-1][1:][candidates]
        defined = (left > 0) & (right > 0)
        if not np.any(defined):
            return None
        indices = candidates[defined]
        l, r = left[defined], right[defined]
        difference = left_m[defined] / l - right_m[defined] / r
        values = (l / total) * (r / total) * difference ** 2 / variance
        values = np.clip(values, np.longdouble(0), np.longdouble(1))
        return indices, values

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
        bmax = np.max(result[1])
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(index)
            pooled += counts

    output = dict(status="NO_BIMODAL_TILE", tile_bmax=tile_bmax,
                  selected_tiles=selected, split_index=None, threshold=None,
                  criterion=None)
    if selected:
        indices, values = scores(pooled)
        best = np.max(values)
        chosen = int(np.flatnonzero(values >= best - np.longdouble("1e-12"))[0])
        split = int(indices[chosen])
        output.update(status="OK", split_index=split,
                      threshold=edges_original[split + 1], criterion=float(values[chosen]))
    return output


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        result = solve(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid()
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
