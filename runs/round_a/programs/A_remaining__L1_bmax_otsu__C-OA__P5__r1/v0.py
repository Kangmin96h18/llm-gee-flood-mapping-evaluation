import json
import math
from pathlib import Path
import numpy as np


def invalid():
    return dict(status='INVALID_INPUT', tile_bmax=None, selected_tiles=None,
                split_index=None, threshold=None, criterion=None)


def solve(data):
    try:
        raw_edges = data['bin_edges']
        tiles = data['tiles']
        bounds = data['threshold_range']
        cutoff = data['bmax_cutoff']
        if not isinstance(raw_edges, list) or len(raw_edges) < 2:
            return invalid()
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw_edges):
            return invalid()
        if not all(a < b for a, b in zip(raw_edges, raw_edges[1:])):
            return invalid()
        if not isinstance(tiles, list) or not tiles:
            return invalid()
        if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
            return invalid()
        if not math.isfinite(cutoff) or not 0 < cutoff < 1:
            return invalid()
        b = len(raw_edges) - 1
        histograms = []
        for tile in tiles:
            counts = tile['counts']
            valid, total = tile['valid_pixels'], tile['tile_pixels']
            if not isinstance(counts, list) or len(counts) != b:
                return invalid()
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in counts):
                return invalid()
            if not isinstance(valid, int) or not isinstance(total, int) or total <= 0 or not 0 <= valid <= total:
                return invalid()
            histograms.append(np.array(counts, dtype=np.longdouble))
    except (KeyError, TypeError, ValueError, OverflowError):
        return invalid()

    edges = np.array(raw_edges, dtype=np.longdouble)
    # Translating and scaling coordinates leaves the variance ratio unchanged.
    offsets = (edges - edges[0]) / (edges[-1] - edges[0])
    x = (offsets[:-1] + offsets[1:]) / 2
    candidates = np.array([s for s in range(b - 1)
                           if bounds[0] <= raw_edges[s + 1] <= bounds[1]], dtype=np.intp)

    def scores(counts):
        if candidates.size == 0 or np.count_nonzero(counts > 0) < 2:
            return None
        weights = counts / np.max(counts)
        total = np.sum(weights, dtype=np.longdouble)
        mean = np.sum(weights * x, dtype=np.longdouble) / total
        centered = x - mean
        variance = np.sum(weights * centered * centered, dtype=np.longdouble) / total
        left = np.cumsum(weights, dtype=np.longdouble)[:-1]
        right = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1][1:]
        indices = candidates[(left[candidates] > 0) & (right[candidates] > 0)]
        if indices.size == 0:
            return None
        first = np.cumsum(weights * centered, dtype=np.longdouble)[:-1]
        second = np.cumsum((weights * centered)[::-1], dtype=np.longdouble)[::-1][1:]
        difference = first[indices] / left[indices] - second[indices] / right[indices]
        eta = (left[indices] / total) * (right[indices] / total) * difference ** 2 / variance
        eta = np.clip(eta, 0, 1)
        return indices, eta

    tile_bmax = []
    selected = []
    pooled = np.zeros(b, dtype=np.longdouble)
    for i, (tile, counts) in enumerate(zip(tiles, histograms)):
        result = scores(counts) if 2 * tile['valid_pixels'] >= tile['tile_pixels'] else None
        if result is None:
            tile_bmax.append(None)
        else:
            maximum = np.max(result[1])
            tile_bmax.append(float(maximum))
            if maximum > np.longdouble(cutoff):
                selected.append(i)
                pooled += counts

    output = dict(status='NO_BIMODAL_TILE', tile_bmax=tile_bmax,
                  selected_tiles=selected, split_index=None, threshold=None, criterion=None)
    if selected:
        indices, eta = scores(pooled)
        maximum = np.max(eta)
        position = int(np.flatnonzero(eta >= maximum - np.longdouble('1e-12'))[0])
        split = int(indices[position])
        output.update(status='OK', split_index=split,
                      threshold=raw_edges[split + 1], criterion=float(eta[position]))
    return output


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        result = solve(data)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError):
        result = invalid()
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
