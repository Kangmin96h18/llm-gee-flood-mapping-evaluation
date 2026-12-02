import json
import math
from pathlib import Path
import numpy as np


def invalid_result():
    return dict(status='INVALID_INPUT', tile_bmax=None, selected_tiles=None,
                split_index=None, threshold=None, criterion=None)


def solve(data):
    edges_raw = data['bin_edges']
    tiles = data['tiles']
    cutoff_raw = data['bmax_cutoff']
    limits = data['threshold_range']
    if not isinstance(edges_raw, list) or len(edges_raw) < 2:
        raise ValueError('bin edges')
    edges = np.asarray(edges_raw, dtype=np.longdouble)
    if edges.ndim != 1 or not np.all(np.isfinite(edges)) or not np.all(edges[1:] > edges[:-1]):
        raise ValueError('bin edges')
    b = len(edges) - 1
    if not isinstance(tiles, list) or not tiles:
        raise ValueError('tiles')
    if len(limits) != 2:
        raise ValueError('range')
    lo, hi = map(np.longdouble, limits)
    cutoff = np.longdouble(cutoff_raw)
    if not (lo <= hi) or not (0 < cutoff < 1):
        raise ValueError('range or cutoff')
    counts_list = []
    eligible = []
    for tile in tiles:
        counts = np.asarray(tile['counts'], dtype=np.longdouble)
        if counts.ndim != 1 or len(counts) != b or not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError('counts')
        valid, pixels = tile['valid_pixels'], tile['tile_pixels']
        if not isinstance(valid, int) or not isinstance(pixels, int) or not (0 <= valid <= pixels and pixels > 0):
            raise ValueError('pixel counts')
        counts_list.append(counts)
        eligible.append(2 * valid >= pixels)

    centers = edges[:-1] / 2 + edges[1:] / 2
    # Translation and scaling leave normalized between-class variance unchanged.
    positions = centers - centers[0]
    if positions[-1] > 0:
        positions = positions / positions[-1]
    candidates = np.flatnonzero((edges[1:-1] >= lo) & (edges[1:-1] <= hi))

    def scores(counts):
        if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
            return None
        # Scale counts to avoid overflow without changing any count shares.
        weights = counts / np.max(counts)
        total = np.sum(weights, dtype=np.longdouble)
        mean = np.sum(weights * positions, dtype=np.longdouble) / total
        variance = np.sum(weights * (positions - mean) ** 2, dtype=np.longdouble) / total
        left_counts = np.cumsum(weights, dtype=np.longdouble)[:-1]
        right_counts = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1][1:]
        left_moments = np.cumsum(weights * positions, dtype=np.longdouble)[:-1]
        right_moments = np.cumsum((weights * positions)[::-1], dtype=np.longdouble)[::-1][1:]
        indices = candidates[(left_counts[candidates] > 0) & (right_counts[candidates] > 0)]
        if indices.size == 0:
            return None
        c0, c1 = left_counts[indices], right_counts[indices]
        m0, m1 = left_moments[indices] / c0, right_moments[indices] / c1
        eta = (c0 / total) * (c1 / total) * (m0 - m1) ** 2 / variance
        eta = np.clip(eta, np.longdouble(0), np.longdouble(1))
        return indices, eta

    bmax_values = []
    selected = []
    for i, counts in enumerate(counts_list):
        scored = scores(counts) if eligible[i] else None
        maximum = np.max(scored[1]) if scored is not None else None
        bmax_values.append(float(maximum) if maximum is not None else None)
        if maximum is not None and maximum > cutoff:
            selected.append(i)
    result = dict(status='NO_BIMODAL_TILE', tile_bmax=bmax_values,
                  selected_tiles=selected, split_index=None, threshold=None, criterion=None)
    if not selected:
        return result
    pooled = np.zeros(b, dtype=np.longdouble)
    for i in selected:
        pooled += counts_list[i]
    indices, eta = scores(pooled)
    maximum = np.max(eta)
    chosen = int(np.flatnonzero(eta >= maximum - np.longdouble('1e-12'))[0])
    split = int(indices[chosen])
    result.update(status='OK', split_index=split,
                  threshold=edges_raw[split + 1], criterion=float(eta[chosen]))
    return result


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        result = solve(data)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        result = invalid_result()
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
