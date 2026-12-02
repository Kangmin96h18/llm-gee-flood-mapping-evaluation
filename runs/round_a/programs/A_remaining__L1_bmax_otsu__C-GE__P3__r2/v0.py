import json
import math
from pathlib import Path
import numpy as np


def is_finite_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def is_integer(x):
    if isinstance(x, bool):
        return False
    return isinstance(x, int)


def write_result(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def write_invalid():
    write_result({
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None
    })


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required_keys = {'bin_edges', 'tiles', 'bmax_cutoff', 'threshold_range'}
    if not required_keys.issubset(data.keys()):
        return False

    bin_edges = data['bin_edges']
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    for e in bin_edges:
        if not is_finite_number(e):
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
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        if not isinstance(counts, list) or len(counts) != B:
            return False
        for c in counts:
            if not is_finite_number(c) or c < 0:
                return False

        if not is_integer(valid_pixels) or not is_integer(tile_pixels):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    if B < 2 or not candidate_splits:
        return {}

    pos_bins = sum(1 for c in counts if c > 0)
    total_count = float(np.sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return {}

    weights = counts / total_count
    mean_total = float(np.sum(weights * centers))
    var_total = float(np.sum(weights * (centers - mean_total) ** 2))
    if var_total <= 0.0:
        return {}

    cum_counts = np.cumsum(counts, dtype=np.float64)
    cum_weighted = np.cumsum(counts * centers, dtype=np.float64)
    total_weighted = cum_weighted[-1]

    etas = {}
    for s in candidate_splits:
        c0 = float(cum_counts[s])
        c1 = float(total_count - c0)
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        p0 = c0 / total_count
        p1 = c1 / total_count
        m0 = float(cum_weighted[s]) / c0
        m1 = float(total_weighted - cum_weighted[s]) / c1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
        etas[s] = float(eta)

    return etas


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
    except Exception:
        write_invalid()
        return

    if not validate_input(data):
        write_invalid()
        return

    bin_edges = [float(x) for x in data['bin_edges']]
    B = len(bin_edges) - 1
    centers = np.array([(bin_edges[i] + bin_edges[i + 1]) * 0.5 for i in range(B)], dtype=np.float64)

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
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        counts = np.array([float(c) for c in tile['counts']], dtype=np.float64)

        if 2 * valid_pixels < tile_pixels:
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
            pooled_counts += counts

    if not selected_tiles:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    pooled_etas = compute_etas(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    eta_max = max(pooled_etas.values())
    chosen_s = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    threshold = float(bin_edges[chosen_s + 1])
    criterion = float(pooled_etas[chosen_s])

    write_result({
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': chosen_s,
        'threshold': threshold,
        'criterion': criterion
    })


if __name__ == '__main__':
    main()
