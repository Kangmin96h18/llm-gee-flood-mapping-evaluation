import json
import math
from pathlib import Path
import numpy as np


def is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required = {'bin_edges', 'tiles', 'bmax_cutoff', 'threshold_range'}
    if not required.issubset(data.keys()):
        return False

    bin_edges = data['bin_edges']
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_finite_number(e) for e in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data['bmax_cutoff']
    if not is_finite_number(bmax_cutoff) or not (0.0 < bmax_cutoff < 1.0):
        return False

    threshold_range = data['threshold_range']
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not (is_finite_number(lo) and is_finite_number(hi)) or lo > hi:
        return False

    tiles = data['tiles']
    if not isinstance(tiles, list) or len(tiles) == 0:
        return False

    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        if not {'counts', 'valid_pixels', 'tile_pixels'}.issubset(tile.keys()):
            return False
        counts = tile['counts']
        vp = tile['valid_pixels']
        tp = tile['tile_pixels']
        if not isinstance(counts, list) or len(counts) != B:
            return False
        if not all(is_finite_number(c) and c >= 0 for c in counts):
            return False
        if not (is_int(vp) and is_int(tp)):
            return False
        if tp <= 0 or vp < 0 or vp > tp:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0)
    total_count = float(sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return {}

    c_arr = np.asarray(counts, dtype=np.float64)
    x_arr = np.asarray(centers, dtype=np.float64)
    N = float(np.sum(c_arr))
    if N <= 0.0:
        return {}

    mean_T = float(np.sum(c_arr * x_arr) / N)
    var_T = float(np.sum(c_arr * (x_arr - mean_T) ** 2) / N)
    if var_T <= 0.0:
        return {}

    cum_count = np.cumsum(c_arr)
    cum_wx = np.cumsum(c_arr * x_arr)
    total_wx = cum_wx[-1]

    etas = {}
    for s in candidate_splits:
        w0 = float(cum_count[s])
        w1 = float(N - w0)
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        p0 = w0 / N
        p1 = w1 / N
        m0 = float(cum_wx[s]) / w0
        m1 = float(total_wx - cum_wx[s]) / w1
        eta = (p0 * p1 * (m0 - m1) ** 2) / var_T
        etas[s] = float(eta)

    return etas


def write_result(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_result({
            'status': 'INVALID_INPUT',
            'tile_bmax': None,
            'selected_tiles': None,
            'split_index': None,
            'threshold': None,
            'criterion': None,
        })
        return

    if not validate_input(data):
        write_result({
            'status': 'INVALID_INPUT',
            'tile_bmax': None,
            'selected_tiles': None,
            'split_index': None,
            'threshold': None,
            'criterion': None,
        })
        return

    bin_edges = [float(e) for e in data['bin_edges']]
    B = len(bin_edges) - 1
    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    lo, hi = float(data['threshold_range'][0]), float(data['threshold_range'][1])
    bmax_cutoff = float(data['bmax_cutoff'])

    candidate_splits = [
        s for s in range(B - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = np.zeros(B, dtype=np.float64)

    for idx, tile in enumerate(data['tiles']):
        vp = int(tile['valid_pixels'])
        tp = int(tile['tile_pixels'])
        counts = [float(c) for c in tile['counts']]

        if 2 * vp < tp or not candidate_splits:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))
            pooled_counts += np.asarray(counts, dtype=np.float64)

    if not selected_tiles:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        })
        return

    pooled_etas = compute_etas(pooled_counts.tolist(), centers, candidate_splits)
    if not pooled_etas:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        })
        return

    eta_max = max(pooled_etas.values())
    chosen_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
    threshold = float(bin_edges[chosen_s + 1])
    criterion = float(pooled_etas[chosen_s])

    write_result({
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(chosen_s),
        'threshold': threshold,
        'criterion': criterion,
    })


if __name__ == '__main__':
    main()
