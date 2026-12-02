import json
import math
import numpy as np


def invalid_result():
    return dict(status="INVALID_INPUT", tile_bmax=None, selected_tiles=None,
                split_index=None, threshold=None, criterion=None)


def solve(data):
    ld = np.longdouble
    edges_raw = data['bin_edges']
    edges = np.asarray(edges_raw, dtype=ld)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or not np.all(edges[1:] > edges[:-1]):
        return invalid_result()
    b = len(edges) - 1
    tiles = data['tiles']
    if not isinstance(tiles, list) or not tiles:
        return invalid_result()
    cutoff = ld(data['bmax_cutoff'])
    lo, hi = map(ld, data['threshold_range'])
    if not (0 < cutoff < 1) or lo > hi:
        return invalid_result()
    counts_list = []
    eligible = []
    for tile in tiles:
        counts = np.asarray(tile['counts'], dtype=ld)
        valid, total = tile['valid_pixels'], tile['tile_pixels']
        if (counts.ndim != 1 or len(counts) != b or not np.all(np.isfinite(counts))
                or np.any(counts < 0) or not isinstance(valid, int) or not isinstance(total, int)
                or total <= 0 or valid < 0 or valid > total):
            return invalid_result()
        counts_list.append(counts)
        eligible.append(2 * valid >= total)

    candidates = np.flatnonzero((edges[1:-1] >= lo) & (edges[1:-1] <= hi))
    centres = edges[:-1] / ld(2) + edges[1:] / ld(2)
    if b > 1:
        span = centres[-1] - centres[0]
        x = (centres - centres[0]) / span
    else:
        x = np.zeros(1, dtype=ld)

    def criteria(counts):
        if len(candidates) == 0 or np.count_nonzero(counts > 0) < 2:
            return None
        w = counts / np.max(counts)
        total = np.sum(w, dtype=ld)
        mean = np.sum(w * x, dtype=ld) / total
        dx = x - mean
        variance = np.sum(w * dx * dx, dtype=ld) / total
        left = np.cumsum(w, dtype=ld)[:-1][candidates]
        right = np.cumsum(w[::-1], dtype=ld)[::-1][1:][candidates]
        defined = (left > 0) & (right > 0)
        if not np.any(defined):
            return None
        splits = candidates[defined]
        left = left[defined]
        right = right[defined]
        deviations = w * dx
        left_m = np.cumsum(deviations, dtype=ld)[:-1][splits] / left
        right_m = np.cumsum(deviations[::-1], dtype=ld)[::-1][1:][splits] / right
        eta = (left / total) * (right / total) * (left_m - right_m) ** 2 / variance
        eta = np.clip(eta, ld(0), ld(1))
        return splits, eta

    bmax = []
    selected = []
    pool = np.zeros(b, dtype=ld)
    for i, counts in enumerate(counts_list):
        values = criteria(counts) if eligible[i] else None
        value = None if values is None else float(np.max(values[1]))
        bmax.append(value)
        if value is not None and value > data['bmax_cutoff']:
            selected.append(i)
            pool += counts

    result = dict(status="NO_BIMODAL_TILE", tile_bmax=bmax, selected_tiles=selected,
                  split_index=None, threshold=None, criterion=None)
    if selected:
        splits, eta = criteria(pool)
        best = np.max(eta)
        pos = int(np.flatnonzero(eta >= best - ld('1e-12'))[0])
        s = int(splits[pos])
        result.update(status="OK", split_index=s, threshold=edges_raw[s + 1],
                      criterion=float(eta[pos]))
    return result


def main():
    with open('input.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    try:
        result = solve(data)
    except (KeyError, ValueError, TypeError, OverflowError):
        result = invalid_result()
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False)


if __name__ == '__main__':
    main()
