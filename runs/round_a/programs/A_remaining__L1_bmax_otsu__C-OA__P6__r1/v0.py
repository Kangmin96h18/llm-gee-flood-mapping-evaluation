import json
import math
from pathlib import Path
import numpy as np


def invalid_result():
    return dict(status='INVALID_INPUT', tile_bmax=None, selected_tiles=None,
                split_index=None, threshold=None, criterion=None)


def validate(data):
    edges = data['bin_edges']
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError('edges')
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in edges):
        raise ValueError('edges')
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('edges')
    b = len(edges) - 1
    tiles = data['tiles']
    if not isinstance(tiles, list) or not tiles:
        raise ValueError('tiles')
    for tile in tiles:
        counts = tile['counts']
        if not isinstance(counts, list) or len(counts) != b:
            raise ValueError('counts')
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in counts):
            raise ValueError('counts')
        valid, total = tile['valid_pixels'], tile['tile_pixels']
        if type(valid) is not int or type(total) is not int or not (0 <= valid <= total and total > 0):
            raise ValueError('pixels')
    cutoff = data['bmax_cutoff']
    if not math.isfinite(cutoff) or not 0 < cutoff < 1:
        raise ValueError('cutoff')
    bounds = data['threshold_range']
    if len(bounds) != 2 or bounds[0] > bounds[1]:
        raise ValueError('range')
    return edges, tiles, cutoff, bounds


def criteria(counts, x, candidates):
    if np.count_nonzero(counts > 0) < 2 or candidates.size == 0:
        return None
    c = counts / np.max(counts)
    total = np.sum(c, dtype=np.longdouble)
    mean = np.sum(c * x, dtype=np.longdouble) / total
    variance = np.sum(c * (x - mean) ** 2, dtype=np.longdouble) / total
    left = np.cumsum(c, dtype=np.longdouble)[candidates]
    right = np.cumsum(c[::-1], dtype=np.longdouble)[::-1][candidates + 1]
    indices = candidates[(left > 0) & (right > 0)]
    if indices.size == 0:
        return None
    lc = np.cumsum(c, dtype=np.longdouble)[indices]
    rc = np.cumsum(c[::-1], dtype=np.longdouble)[::-1][indices + 1]
    weighted = c * x
    lm = np.cumsum(weighted, dtype=np.longdouble)[indices] / lc
    rm = np.cumsum(weighted[::-1], dtype=np.longdouble)[::-1][indices + 1] / rc
    eta = (lc / total) * (rc / total) * (lm - rm) ** 2 / variance
    eta = np.clip(eta, np.longdouble(0), np.longdouble(1))
    return indices, eta


def solve(data):
    edges, tiles, cutoff, bounds = validate(data)
    e = np.array(edges, dtype=np.longdouble)
    # An affine change of bin centres leaves the criterion unchanged.
    e = (e - e[0]) / (e[-1] - e[0])
    x = (e[:-1] + e[1:]) / 2
    candidates = np.array([i for i in range(len(edges) - 2)
                           if bounds[0] <= edges[i + 1] <= bounds[1]], dtype=np.int64)
    bmax_values = []
    selected = []
    for i, tile in enumerate(tiles):
        values = None
        if 2 * tile['valid_pixels'] >= tile['tile_pixels']:
            values = criteria(np.array(tile['counts'], dtype=np.longdouble), x, candidates)
        if values is None:
            bmax_values.append(None)
        else:
            bmax = np.max(values[1])
            bmax_values.append(float(bmax))
            if bmax > np.longdouble(cutoff):
                selected.append(i)
    result = dict(status='NO_BIMODAL_TILE', tile_bmax=bmax_values,
                  selected_tiles=selected, split_index=None, threshold=None, criterion=None)
    if not selected:
        return result
    pooled = np.zeros(len(x), dtype=np.longdouble)
    scale = max(max(tiles[i]['counts']) for i in selected)
    for i in selected:
        pooled += np.array(tiles[i]['counts'], dtype=np.longdouble) / np.longdouble(scale)
    indices, eta = criteria(pooled, x, candidates)
    best = np.max(eta)
    chosen = int(np.flatnonzero(eta >= best - np.longdouble('1e-12'))[0])
    split = int(indices[chosen])
    result.update(status='OK', split_index=split, threshold=edges[split + 1], criterion=float(eta[chosen]))
    return result


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        result = solve(data)
    except (ValueError, TypeError, KeyError, OverflowError, IndexError):
        result = invalid_result()
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
