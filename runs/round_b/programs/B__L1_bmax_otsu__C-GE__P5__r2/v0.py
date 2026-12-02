import json
import math
from pathlib import Path


def is_valid_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_valid_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def write_result(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def write_invalid():
    write_result({
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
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
        if not is_valid_number(e):
            return False
    for i in range(len(bin_edges) - 1):
        if not (float(bin_edges[i]) < float(bin_edges[i + 1])):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data['bmax_cutoff']
    if not is_valid_number(bmax_cutoff) or not (0.0 < float(bmax_cutoff) < 1.0):
        return False

    threshold_range = data['threshold_range']
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not is_valid_number(lo) or not is_valid_number(hi) or float(lo) > float(hi):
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
            if not is_valid_number(c) or float(c) < 0.0:
                return False

        if not is_valid_int(valid_pixels) or not is_valid_int(tile_pixels):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total_count = math.fsum(counts)
    if total_count <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    total_wx = math.fsum(c * x for c, x in zip(counts, centers))
    mean_total = total_wx / total_count
    var_total = math.fsum(c * ((x - mean_total) ** 2) for c, x in zip(counts, centers)) / total_count
    if var_total <= 0.0:
        return {}

    prefix_count = [0.0] * B
    prefix_wx = [0.0] * B
    acc_c = 0.0
    acc_wx = 0.0
    for i in range(B):
        acc_c += counts[i]
        acc_wx += counts[i] * centers[i]
        prefix_count[i] = acc_c
        prefix_wx[i] = acc_wx

    etas = {}
    for s in candidate_splits:
        c0 = prefix_count[s]
        c1 = total_count - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        p0 = c0 / total_count
        p1 = c1 / total_count
        m0 = prefix_wx[s] / c0
        m1 = (total_wx - prefix_wx[s]) / c1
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

    bin_edges = [float(e) for e in data['bin_edges']]
    B = len(bin_edges) - 1
    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    lo = float(data['threshold_range'][0])
    hi = float(data['threshold_range'][1])
    bmax_cutoff = float(data['bmax_cutoff'])

    candidate_splits = [
        s for s in range(B - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(data['tiles']):
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])
        counts = [float(c) for c in tile['counts']]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = max(etas.values())
        tile_bmax.append(float(bmax))
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))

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

    pooled_counts = [0.0] * B
    for idx in selected_tiles:
        t_counts = data['tiles'][idx]['counts']
        for i in range(B):
            pooled_counts[i] += float(t_counts[i])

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
    chosen_s = None
    for s in candidate_splits:
        if s in pooled_etas and pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    write_result({
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(chosen_s),
        'threshold': float(bin_edges[chosen_s + 1]),
        'criterion': float(pooled_etas[chosen_s]),
    })


if __name__ == '__main__':
    main()
