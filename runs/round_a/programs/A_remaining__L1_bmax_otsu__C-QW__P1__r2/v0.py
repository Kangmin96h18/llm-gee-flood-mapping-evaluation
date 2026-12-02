import json
import numpy as np
import sys

def write_result(result):
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f)

def write_invalid():
    write_result({
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None
    })

def compute_eta(counts, centres, s, total_count, sigma2):
    """Compute eta for split s. Returns None if undefined."""
    c0 = counts[:s+1].sum()
    c1 = counts[s+1:].sum()
    if c0 == 0.0 or c1 == 0.0:
        return None
    m0 = np.dot(counts[:s+1], centres[:s+1]) / c0
    m1 = np.dot(counts[s+1:], centres[s+1:]) / c1
    P0 = c0 / total_count
    P1 = c1 / total_count
    eta = P0 * P1 * (m0 - m1) ** 2 / sigma2
    return eta

def main():
    try:
        with open('input.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        write_invalid()
        return

    # Validate structure
    try:
        bin_edges = data['bin_edges']
        tiles = data['tiles']
        bmax_cutoff = data['bmax_cutoff']
        threshold_range = data['threshold_range']
        lo = threshold_range[0]
        hi = threshold_range[1]
    except (KeyError, TypeError, IndexError):
        write_invalid()
        return

    # Validate bin_edges
    try:
        if not isinstance(bin_edges, list) or len(bin_edges) < 2:
            write_invalid()
            return
        for v in bin_edges:
            if not np.isfinite(v):
                write_invalid()
                return
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] >= bin_edges[i + 1]:
                write_invalid()
                return
    except (TypeError, ValueError):
        write_invalid()
        return

    B = len(bin_edges) - 1

    # Validate bmax_cutoff and threshold_range
    try:
        bmax_cutoff = float(bmax_cutoff)
        lo = float(lo)
        hi = float(hi)
        if not (0.0 < bmax_cutoff < 1.0):
            write_invalid()
            return
        if lo > hi:
            write_invalid()
            return
        if not np.isfinite(lo) or not np.isfinite(hi) or not np.isfinite(bmax_cutoff):
            write_invalid()
            return
    except (TypeError, ValueError):
        write_invalid()
        return

    # Validate tiles
    if not isinstance(tiles, list) or len(tiles) == 0:
        write_invalid()
        return

    for tile in tiles:
        try:
            counts = tile['counts']
            valid_pixels = tile['valid_pixels']
            tile_pixels = tile['tile_pixels']

            if not isinstance(counts, list) or len(counts) != B:
                write_invalid()
                return
            for c in counts:
                cf = float(c)
                if not np.isfinite(cf) or cf < 0:
                    write_invalid()
                    return
            if not isinstance(valid_pixels, int) or not isinstance(tile_pixels, int):
                write_invalid()
                return
            if valid_pixels < 0 or tile_pixels <= 0 or valid_pixels > tile_pixels:
                write_invalid()
                return
        except (KeyError, TypeError, ValueError):
            write_invalid()
            return

    # Compute bin centres
    bin_edges_arr = np.array(bin_edges, dtype=np.float64)
    centres = (bin_edges_arr[:-1] + bin_edges_arr[1:]) / 2.0

    # Determine valid candidate splits based on threshold_range
    valid_splits = []
    for s in range(B - 1):
        edge_val = bin_edges[s + 1]
        if lo <= edge_val <= hi:
            valid_splits.append(s)

    # Process each tile
    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        counts = np.array(tile['counts'], dtype=np.float64)
        valid_pixels = tile['valid_pixels']
        tile_pixels = tile['tile_pixels']

        # Eligibility: 2 * valid_pixels >= tile_pixels
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        # Check if histogram eta is defined
        total_count = counts.sum()
        if total_count == 0.0:
            tile_bmax.append(None)
            continue

        positive_bins = int(np.sum(counts > 0))
        if positive_bins < 2:
            tile_bmax.append(None)
            continue

        # Compute sigma2 (population variance)
        mean_val = np.dot(counts, centres) / total_count
        sigma2 = np.dot(counts, (centres - mean_val) ** 2) / total_count

        # sigma2 should be > 0 given >= 2 positive bins with distinct centres
        # but apply the rule directly
        if sigma2 == 0.0:
            tile_bmax.append(None)
            continue

        # Compute eta for each valid split, find Bmax
        best_eta = None
        for s in valid_splits:
            eta = compute_eta(counts, centres, s, total_count, sigma2)
            if eta is not None:
                if best_eta is None or eta > best_eta:
                    best_eta = eta

        if best_eta is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(float(best_eta))
            if best_eta > bmax_cutoff:
                selected_tiles.append(idx)

    # If no tile selected
    if len(selected_tiles) == 0:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None
        })
        return

    # Pool selected tiles
    pooled_counts = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled_counts += np.array(tiles[idx]['counts'], dtype=np.float64)

    # Otsu on pooled histogram
    total_count_pool = pooled_counts.sum()
    if total_count_pool == 0.0 or int(np.sum(pooled_counts > 0)) < 2:
        # Shouldn't happen with valid selected tiles, but handle gracefully
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None
        })
        return

    mean_pool = np.dot(pooled_counts, centres) / total_count_pool
    sigma2_pool = np.dot(pooled_counts, (centres - mean_pool) ** 2) / total_count_pool

    if sigma2_pool == 0.0:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None
        })
        return

    # Find eta_max over valid splits
    eta_max = None
    for s in valid_splits:
        eta = compute_eta(pooled_counts, centres, s, total_count_pool, sigma2_pool)
        if eta is not None:
            if eta_max is None or eta > eta_max:
                eta_max = eta

    if eta_max is None:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None
        })
        return

    # Choose smallest s with eta(s) >= eta_max - 1e-12
    final_s = None
    final_eta = None
    for s in valid_splits:
        eta = compute_eta(pooled_counts, centres, s, total_count_pool, sigma2_pool)
        if eta is not None and eta >= eta_max - 1e-12:
            final_s = s
            final_eta = eta
            break

    if final_s is None:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None
        })
        return

    threshold_val = float(bin_edges[final_s + 1])
    criterion_val = float(final_eta)

    write_result({
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(final_s),
        "threshold": threshold_val,
        "criterion": criterion_val
    })

if __name__ == '__main__':
    main()
