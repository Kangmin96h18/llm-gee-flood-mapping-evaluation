import json
import math
from pathlib import Path
import numpy as np


def is_finite_number(x):
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def is_int_number(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if isinstance(x, float) and math.isfinite(x) and x.is_integer():
        return True
    return False


def validate_input(data):
    if not isinstance(data, dict):
        return False
    for key in ('bin_edges', 'tiles', 'bmax_cutoff', 'threshold_range'):
        if key not in data:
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
    if not is_finite_number(lo) or not is_finite_number(hi) or not (lo <= hi):
        return False

    tiles = data['tiles']
    if not isinstance(tiles, list) or len(tiles) == 0:
        return False

    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        for key in ('counts', 'valid_pixels', 'tile_pixels'):
            if key not in tile:
                return False
        counts = tile['counts']
        if not isinstance(counts, list) or len(counts) != B:
            return False
        for c in counts:
            if not is_finite_number(c) or c < 0:
                return False
        vp = tile['valid_pixels']
        tp = tile['tile_pixels']
        if not is_int_number(vp) or not is_int_number(tp):
            return False
        vp = int(vp)
        tp = int(tp)
        if tp <= 0 or vp < 0 or vp > tp:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    if B < 2 or not candidate_splits:
        return {}

    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(np.sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return {}

    p = counts / total
    mu_T = float(np.sum(p * centers))
    sigma_T2 = float(np.sum(p * ((centers - mu_T) ** 2)))
    if sigma_T2 <= 0.0:
        return {}

    cum_c = np.cumsum(counts)
    cum_cx = np.cumsum(counts * centers)
    total_cx = cum_cx[-1]

    etas = {}
    for s in candidate_splits:
        c0 = float(cum_c[s])
        c1 = float(total - c0)
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        P0 = c0 / total
        P1 = c1 / total
        m0 = float(cum_cx[s]) / c0
        m1 = float(total_cx - cum_cx[s]) / c1
        eta = (P0 * P1 * ((m0 - m1) ** 2)) / sigma_T2
        if math.isfinite(eta):
            etas[s] = float(eta)
    return etas


def write_result(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def main():
    invalid_response = {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
    except Exception:
        write_result(invalid_response)
        return

    if not validate_input(data):
        write_result(invalid_response)
        return

    bin_edges = [float(x) for x in data['bin_edges']]
    B = len(bin_edges) - 1
    edges_arr = np.array(bin_edges, dtype=np.float64)
    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])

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
        counts = np.array([float(c) for c in tile['counts']], dtype=np.float64)

        if 2 * vp < tp:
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
            'criterion': None,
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
