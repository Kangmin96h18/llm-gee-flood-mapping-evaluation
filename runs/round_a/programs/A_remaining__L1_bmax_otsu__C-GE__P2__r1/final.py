import json
import math
from pathlib import Path
import numpy as np


def is_real_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_integer(val):
    return isinstance(val, int) and not isinstance(val, bool)


def validate_input(data):
    if not isinstance(data, dict):
        return False

    required_keys = {'bin_edges', 'tiles', 'bmax_cutoff', 'threshold_range'}
    if not required_keys.issubset(data.keys()):
        return False

    bin_edges = data['bin_edges']
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    for x in bin_edges:
        if not is_real_number(x):
            return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data['bmax_cutoff']
    if not is_real_number(bmax_cutoff) or not (0.0 < bmax_cutoff < 1.0):
        return False

    threshold_range = data['threshold_range']
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not is_real_number(lo) or not is_real_number(hi) or not (lo <= hi):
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
            if not is_real_number(c) or c < 0.0:
                return False

        if not is_integer(valid_pixels) or not is_integer(tile_pixels):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_etas(counts, bin_centres, candidate_splits):
    B = len(counts)
    if B < 2 or not candidate_splits:
        return {}

    pos_bins = sum(1 for c in counts if c > 0.0)
    total_count = float(np.sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return {}

    c_arr = np.asarray(counts, dtype=np.float64)
    x_arr = np.asarray(bin_centres, dtype=np.float64)

    mean_total = float(np.sum(c_arr * x_arr) / total_count)
    sigma_t2 = float(np.sum(c_arr * ((x_arr - mean_total) ** 2)) / total_count)
    if sigma_t2 <= 0.0 or not math.isfinite(sigma_t2):
        return {}

    cum_count = np.cumsum(c_arr)
    cum_wx = np.cumsum(c_arr * x_arr)
    total_wx = cum_wx[-1]

    etas = {}
    for s in candidate_splits:
        c0 = float(cum_count[s])
        c1 = float(total_count - c0)
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        p0 = c0 / total_count
        p1 = c1 / total_count
        m0 = float(cum_wx[s]) / c0
        m1 = float(total_wx - cum_wx[s]) / c1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t2
        if math.isfinite(eta):
            etas[s] = float(eta)

    return etas


def write_result(result):
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding='utf-8'
    )


def main():
    try:
        raw_text = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw_text)
    except Exception:
        write_result({
            'status': 'INVALID_INPUT',
            'tile_bmax': None,
            'selected_tiles': None,
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    if not validate_input(data):
        write_result({
            'status': 'INVALID_INPUT',
            'tile_bmax': None,
            'selected_tiles': None,
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    bin_edges = [float(x) for x in data['bin_edges']]
    B = len(bin_edges) - 1
    bin_centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    lo = float(data['threshold_range'][0])
    hi = float(data['threshold_range'][1])
    bmax_cutoff = float(data['bmax_cutoff'])
    tiles = data['tiles']

    candidate_splits = [
        s for s in range(B - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        counts = [float(c) for c in tile['counts']]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, bin_centres, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)

        if bmax_val > bmax_cutoff:
            selected_tiles.append(int(idx))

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

    pooled_counts = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled_counts += np.asarray(tiles[idx]['counts'], dtype=np.float64)

    pooled_etas = compute_etas(pooled_counts.tolist(), bin_centres, candidate_splits)
    if not pooled_etas:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    eta_max = max(pooled_etas.values())
    chosen_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
    chosen_threshold = float(bin_edges[chosen_s + 1])
    chosen_criterion = float(pooled_etas[chosen_s])

    write_result({
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(chosen_s),
        'threshold': chosen_threshold,
        'criterion': chosen_criterion
    })


if __name__ == '__main__':
    main()
