import json
from pathlib import Path
import numpy as np


def main():
    # --- Read input ---
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        _write_invalid()
        return

    # --- Validate and extract ---
    try:
        bin_edges = list(data['bin_edges'])
        tiles = list(data['tiles'])
        bmax_cutoff = float(data['bmax_cutoff'])
        threshold_range = data['threshold_range']
        lo = float(threshold_range[0])
        hi = float(threshold_range[1])

        B = len(bin_edges) - 1
        if B < 1:
            raise ValueError
        for v in bin_edges:
            if not np.isfinite(v):
                raise ValueError
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] >= bin_edges[i + 1]:
                raise ValueError
        if not (0.0 < bmax_cutoff < 1.0):
            raise ValueError
        if lo > hi:
            raise ValueError
        if len(tiles) == 0:
            raise ValueError

        parsed_tiles = []
        for tile in tiles:
            counts = list(tile['counts'])
            valid_pixels = int(tile['valid_pixels'])
            tile_pixels = int(tile['tile_pixels'])
            if len(counts) != B:
                raise ValueError
            for c in counts:
                cf = float(c)
                if cf < 0 or not np.isfinite(cf):
                    raise ValueError
            if valid_pixels < 0:
                raise ValueError
            if tile_pixels <= 0:
                raise ValueError
            if valid_pixels > tile_pixels:
                raise ValueError
            parsed_tiles.append((np.array(counts, dtype=np.float64), valid_pixels, tile_pixels))

    except (KeyError, TypeError, ValueError, IndexError):
        _write_invalid()
        return

    # --- Bin centres ---
    centres = np.array([(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)])

    # --- Candidate splits ---
    candidate_splits = [s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi]

    # --- Helper: compute eta for all candidate splits on a histogram ---
    def compute_etas(counts_arr):
        total = float(np.sum(counts_arr))
        if total == 0.0:
            return None
        pos_bins = int(np.sum(counts_arr > 0))
        if pos_bins < 2:
            return None
        mean_all = float(np.dot(counts_arr, centres)) / total
        sigma2 = float(np.dot(counts_arr, (centres - mean_all) ** 2)) / total
        if sigma2 <= 0.0:
            return None
        result = {}
        for s in candidate_splits:
            c0 = float(np.sum(counts_arr[:s + 1]))
            c1 = float(np.sum(counts_arr[s + 1:]))
            if c0 == 0.0 or c1 == 0.0:
                continue
            P0 = c0 / total
            P1 = c1 / total
            m0 = float(np.dot(counts_arr[:s + 1], centres[:s + 1])) / c0
            m1 = float(np.dot(counts_arr[s + 1:], centres[s + 1:])) / c1
            eta = P0 * P1 * (m0 - m1) ** 2 / sigma2
            result[s] = eta
        return result

    # --- Per-tile Bmax and selection ---
    tile_bmax = []
    selected_tiles = []

    for idx, (counts_arr, valid_pixels, tile_pixels) in enumerate(parsed_tiles):
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = compute_etas(counts_arr)
        if etas is None or len(etas) == 0:
            tile_bmax.append(None)
            continue
        bmax_val = max(etas.values())
        tile_bmax.append(float(bmax_val))
        if bmax_val > bmax_cutoff:
            selected_tiles.append(idx)

    # --- No selected tiles ---
    if len(selected_tiles) == 0:
        result = {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    # --- Pool counts ---
    pooled = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled += parsed_tiles[idx][0]

    # --- Otsu on pooled ---
    etas = compute_etas(pooled)
    if etas is None or len(etas) == 0:
        result = {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }
        Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        return

    eta_max = max(etas.values())
    best_s = None
    for s in sorted(etas.keys()):
        if etas[s] >= eta_max - 1e-12:
            best_s = s
            break

    result = {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(best_s),
        'threshold': float(bin_edges[best_s + 1]),
        'criterion': float(etas[best_s]),
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def _write_invalid():
    result = {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
