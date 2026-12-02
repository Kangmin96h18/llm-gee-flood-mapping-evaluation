import json
import numpy as np
from pathlib import Path


def write_invalid():
    result = {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def validate_input(data):
    """Return True if input satisfies all structural constraints."""
    try:
        bin_edges = data['bin_edges']
        tiles = data['tiles']
        bmax_cutoff = data['bmax_cutoff']
        threshold_range = data['threshold_range']

        if not isinstance(bin_edges, list) or len(bin_edges) < 2:
            return False
        B = len(bin_edges) - 1

        for e in bin_edges:
            if isinstance(e, bool) or not isinstance(e, (int, float)):
                return False
            if not np.isfinite(e):
                return False
        for i in range(len(bin_edges) - 1):
            if bin_edges[i + 1] <= bin_edges[i]:
                return False

        if not isinstance(tiles, list) or len(tiles) == 0:
            return False

        for tile in tiles:
            if not isinstance(tile, dict):
                return False
            if 'counts' not in tile or 'valid_pixels' not in tile or 'tile_pixels' not in tile:
                return False

            counts = tile['counts']
            valid_pixels = tile['valid_pixels']
            tile_pixels = tile['tile_pixels']

            if not isinstance(counts, list) or len(counts) != B:
                return False

            for c in counts:
                if isinstance(c, bool) or not isinstance(c, (int, float)):
                    return False
                if c < 0 or not np.isfinite(c):
                    return False

            if isinstance(valid_pixels, bool) or not isinstance(valid_pixels, (int, float)):
                return False
            if isinstance(tile_pixels, bool) or not isinstance(tile_pixels, (int, float)):
                return False

            if tile_pixels <= 0:
                return False
            if valid_pixels < 0:
                return False
            if valid_pixels > tile_pixels:
                return False

        if isinstance(bmax_cutoff, bool) or not isinstance(bmax_cutoff, (int, float)):
            return False
        if not (0 < bmax_cutoff < 1):
            return False

        if not isinstance(threshold_range, list) or len(threshold_range) != 2:
            return False
        lo, hi = threshold_range
        if isinstance(lo, bool) or not isinstance(lo, (int, float)):
            return False
        if isinstance(hi, bool) or not isinstance(hi, (int, float)):
            return False
        if lo > hi:
            return False

        return True
    except (KeyError, TypeError, IndexError, ValueError):
        return False


def compute_eta_for_splits(counts_arr, bin_edges, lo, hi):
    """Compute eta(s) for all valid candidate splits. Returns dict {s: eta_value}."""
    B = len(counts_arr)
    centres = np.array([(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)])

    total_count = np.sum(counts_arr)
    if total_count == 0:
        return {}

    # Undefined if fewer than two bins have positive count
    if np.sum(counts_arr > 0) < 2:
        return {}

    # Population variance of the whole histogram
    mean_all = np.sum(counts_arr * centres) / total_count
    sigma_t_sq = np.sum(counts_arr * (centres - mean_all) ** 2) / total_count

    if sigma_t_sq <= 0:
        return {}

    results = {}
    for s in range(B - 1):
        edge_val = bin_edges[s + 1]
        if edge_val < lo or edge_val > hi:
            continue

        count0 = np.sum(counts_arr[:s + 1])
        count1 = np.sum(counts_arr[s + 1:])

        if count0 == 0 or count1 == 0:
            continue

        P0 = count0 / total_count
        P1 = count1 / total_count

        m0 = np.sum(counts_arr[:s + 1] * centres[:s + 1]) / count0
        m1 = np.sum(counts_arr[s + 1:] * centres[s + 1:]) / count1

        eta = P0 * P1 * (m0 - m1) ** 2 / sigma_t_sq
        results[s] = float(eta)

    return results


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_invalid()
        return

    if not validate_input(data):
        write_invalid()
        return

    bin_edges = data['bin_edges']
    tiles = data['tiles']
    bmax_cutoff = float(data['bmax_cutoff'])
    lo = float(data['threshold_range'][0])
    hi = float(data['threshold_range'][1])
    B = len(bin_edges) - 1

    # Step 1 & 2: Eligibility and Bmax
    tile_bmax = []
    for tile in tiles:
        counts_arr = np.array(tile['counts'], dtype=np.float64)
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        # Eligibility: 2 * valid_pixels >= tile_pixels
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        eta_dict = compute_eta_for_splits(counts_arr, bin_edges, lo, hi)

        if len(eta_dict) == 0:
            tile_bmax.append(None)
            continue

        bmax_val = max(eta_dict.values())
        tile_bmax.append(bmax_val)

    # Step 3: Selection (strictly greater than cutoff)
    selected_tiles = []
    for i, bmax_val in enumerate(tile_bmax):
        if bmax_val is not None and bmax_val > bmax_cutoff:
            selected_tiles.append(i)

    # Steps 4 & 5: Pooling and Otsu split
    if len(selected_tiles) == 0:
        result = {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None
        }
    else:
        pooled_counts = np.zeros(B, dtype=np.float64)
        for idx in selected_tiles:
            pooled_counts += np.array(tiles[idx]['counts'], dtype=np.float64)

        eta_dict = compute_eta_for_splits(pooled_counts, bin_edges, lo, hi)

        if len(eta_dict) == 0:
            result = {
                'status': 'NO_BIMODAL_TILE',
                'tile_bmax': tile_bmax,
                'selected_tiles': selected_tiles,
                'split_index': None,
                'threshold': None,
                'criterion': None
            }
        else:
            eta_max = max(eta_dict.values())
            best_s = None
            for s in range(B - 1):
                if s in eta_dict and eta_dict[s] >= eta_max - 1e-12:
                    best_s = s
                    break

            result = {
                'status': 'OK',
                'tile_bmax': tile_bmax,
                'selected_tiles': selected_tiles,
                'split_index': int(best_s),
                'threshold': float(bin_edges[best_s + 1]),
                'criterion': float(eta_dict[best_s])
            }

    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
