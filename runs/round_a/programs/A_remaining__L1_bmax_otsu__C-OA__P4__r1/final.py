import json
import math
import numpy as np


def invalid_result():
    return {"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
            "split_index": None, "threshold": None, "criterion": None}


def evaluate_histogram(counts, centres, candidates):
    occupied = np.flatnonzero(counts > 0)
    if occupied.size < 2 or candidates.size == 0:
        return None
    # Only occupied bins enter the numerical calculation; empty, distant bins
    # should not reduce the precision of the variance.
    w = counts[occupied].astype(np.longdouble)
    w /= np.max(w)
    x = centres[occupied].copy()
    x -= x[0]
    x /= x[-1]
    total = np.sum(w, dtype=np.longdouble)
    mean = np.sum(w * x, dtype=np.longdouble) / total
    residual = x - mean
    variance = np.sum(w * residual * residual, dtype=np.longdouble) / total
    left_w = np.cumsum(w, dtype=np.longdouble)[:-1]
    right_w = np.cumsum(w[::-1], dtype=np.longdouble)[::-1][1:]
    moments = w * residual
    left_m = np.cumsum(moments, dtype=np.longdouble)[:-1] / left_w
    right_m = np.cumsum(moments[::-1], dtype=np.longdouble)[::-1][1:] / right_w
    eta = (left_w / total) * (right_w / total) * (left_m - right_m) ** 2 / variance
    boundaries = np.searchsorted(occupied, candidates, side="right") - 1
    defined = (boundaries >= 0) & (boundaries < occupied.size - 1)
    if not np.any(defined):
        return None
    return candidates[defined], eta[boundaries[defined]]


def solve(data):
    edges_input = data["bin_edges"]
    if len(edges_input) < 2 or any(not math.isfinite(v) for v in edges_input):
        return invalid_result()
    if any(a >= b for a, b in zip(edges_input, edges_input[1:])):
        return invalid_result()
    edges = np.asarray(edges_input, dtype=np.longdouble)
    bins = len(edges_input) - 1
    centres = edges[:-1] / 2 + edges[1:] / 2
    lo, hi = data["threshold_range"]
    candidates = np.flatnonzero((edges[1:-1] >= lo) & (edges[1:-1] <= hi))
    tiles = data["tiles"]
    if not tiles:
        return invalid_result()
    arrays = []
    for tile in tiles:
        counts = tile["counts"]
        valid = tile["valid_pixels"]
        size = tile["tile_pixels"]
        if (len(counts) != bins or size <= 0 or valid < 0 or valid > size
                or any(not math.isfinite(v) or v < 0 for v in counts)):
            return invalid_result()
        arrays.append(np.asarray(counts, dtype=np.longdouble))
    bmax_values = []
    selected = []
    pooled = np.zeros(bins, dtype=np.longdouble)
    cutoff = np.longdouble(data["bmax_cutoff"])
    for index, (tile, counts) in enumerate(zip(tiles, arrays)):
        evaluated = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            evaluated = evaluate_histogram(counts, centres, candidates)
        if evaluated is None:
            bmax_values.append(None)
            continue
        bmax = np.max(evaluated[1])
        bmax_values.append(float(bmax))
        if bmax > cutoff:
            selected.append(index)
            pooled += counts
    result = {"status": "NO_BIMODAL_TILE", "tile_bmax": bmax_values,
              "selected_tiles": selected, "split_index": None,
              "threshold": None, "criterion": None}
    if not selected:
        return result
    splits, values = evaluate_histogram(pooled, centres, candidates)
    maximum = np.max(values)
    choice = int(np.flatnonzero(values >= maximum - np.longdouble("1e-12"))[0])
    split = int(splits[choice])
    result.update(status="OK", split_index=split,
                  threshold=edges_input[split + 1], criterion=float(values[choice]))
    return result


def main():
    with open("input.json", "r", encoding="utf-8") as source:
        data = json.load(source)
    try:
        result = solve(data)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        result = invalid_result()
    with open("result.json", "w", encoding="utf-8") as destination:
        json.dump(result, destination, allow_nan=False)


if __name__ == "__main__":
    main()
