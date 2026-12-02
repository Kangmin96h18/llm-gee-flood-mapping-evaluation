import json
import math
from pathlib import Path
import numpy as np


def invalid_result():
    return dict(status='INVALID_INPUT', tile_bmax=None, selected_tiles=None,
                split_index=None, threshold=None, criterion=None)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate(data):
    edges = data['bin_edges']
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError('Invalid edges')
    if not all(finite_number(v) for v in edges):
        raise ValueError('Nonfinite edges')
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Edges not increasing')
    tiles = data['tiles']
    if not isinstance(tiles, list) or not tiles:
        raise ValueError('Invalid tiles')
    for tile in tiles:
        counts = tile['counts']
        if not isinstance(counts, list) or len(counts) != len(edges) - 1:
            raise ValueError('Invalid histogram length')
        if not all(finite_number(v) and v >= 0 for v in counts):
            raise ValueError('Invalid counts')
        v, t = tile['valid_pixels'], tile['tile_pixels']
        if type(v) is not int or type(t) is not int or not 0 <= v <= t or t <= 0:
            raise ValueError('Invalid pixel counts')
    cutoff = data['bmax_cutoff']
    if not finite_number(cutoff) or not 0 < cutoff < 1:
        raise ValueError('Invalid cutoff')
    bounds = data['threshold_range']
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError('Invalid threshold range')
    if not all(finite_number(v) for v in bounds) or bounds[0] > bounds[1]:
        raise ValueError('Invalid threshold range')


def solve(data):
    edges = np.asarray(data['bin_edges'], dtype=np.longdouble)
    centers = edges[:-1] / 2 + edges[1:] / 2
    if len(centers) > 1:
        centers = (centers - centers[0]) / (centers[-1] - centers[0])
    else:
        centers = np.zeros(1, dtype=np.longdouble)
    lo, hi = data['threshold_range']
    candidates = np.flatnonzero((edges[1:-1] >= np.longdouble(lo)) &
                                (edges[1:-1] <= np.longdouble(hi)))

    def criteria(counts):
        if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
            return None
        weights = counts / np.max(counts)
        weights = weights / np.sum(weights)
        mean = np.sum(weights * centers)
        variance = np.sum(weights * (centers - mean) ** 2)
        left_weights = np.cumsum(weights)[:-1]
        right_weights = np.cumsum(weights[::-1])[::-1][1:]
        left_moments = np.cumsum(weights * centers)[:-1]
        right_moments = np.cumsum((weights * centers)[::-1])[::-1][1:]
        indices = candidates[(left_weights[candidates] > 0) &
                             (right_weights[candidates] > 0)]
        if indices.size == 0:
            return None
        p0 = left_weights[indices]
        p1 = right_weights[indices]
        difference = left_moments[indices] / p0 - right_moments[indices] / p1
        eta = (p0 * p1) * difference ** 2 / variance
        eta = np.clip(eta, 0, 1)
        return indices, eta

    tile_bmax = []
    selected = []
    pooled = np.zeros(len(centers), dtype=np.longdouble)
    for i, tile in enumerate(data['tiles']):
        counts = np.asarray(tile['counts'], dtype=np.longdouble)
        result = None
        if 2 * tile['valid_pixels'] >= tile['tile_pixels']:
            result = criteria(counts)
        bmax = None if result is None else float(np.max(result[1]))
        tile_bmax.append(bmax)
        if bmax is not None and bmax > data['bmax_cutoff']:
            selected.append(i)
            pooled += counts

    output = dict(status='NO_BIMODAL_TILE', tile_bmax=tile_bmax,
                  selected_tiles=selected, split_index=None,
                  threshold=None, criterion=None)
    if selected:
        indices, eta = criteria(pooled)
        best = np.max(eta)
        position = int(np.flatnonzero(eta >= best - np.longdouble('1e-12'))[0])
        split = int(indices[position])
        output.update(status='OK', split_index=split,
                      threshold=data['bin_edges'][split + 1],
                      criterion=float(eta[position]))
    return output


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        validate(data)
    except (ValueError, TypeError, KeyError, OverflowError):
        result = invalid_result()
    else:
        result = solve(data)
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
