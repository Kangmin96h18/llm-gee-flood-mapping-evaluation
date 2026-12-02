import json
import math
from pathlib import Path


def compute_sigma_t_sq(counts, centers, total_count):
    """Population variance of the histogram."""
    mu = sum(centers[i] * counts[i] for i in range(len(counts))) / total_count
    return sum(counts[i] * (centers[i] - mu) ** 2 for i in range(len(counts))) / total_count


def compute_eta_for_split(counts, centers, s, total_count, sigma_t_sq):
    """Compute eta(s). Returns None if the split is undefined."""
    n = len(counts)
    sum0 = sum(counts[:s + 1])
    sum1 = sum(counts[s + 1:])

    if sum0 == 0 or sum1 == 0:
        return None

    m0 = sum(centers[i] * counts[i] for i in range(s + 1)) / sum0
    m1 = sum(centers[i] * counts[i] for i in range(s + 1, n)) / sum1

    P0 = sum0 / total_count
    P1 = sum1 / total_count

    return P0 * P1 * (m0 - m1) ** 2 / sigma_t_sq


def count_positive_bins(counts):
    return sum(1 for c in counts if c > 0)


def process(data):
    bin_edges = data['bin_edges']
    tiles = data['tiles']
    bmax_cutoff = data['bmax_cutoff']
    threshold_range = data['threshold_range']

    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        raise ValueError("bin_edges too short")
    if not isinstance(tiles, list) or len(tiles) == 0:
        raise ValueError("tiles empty")
    if not isinstance(threshold_range, (list, tuple)) or len(threshold_range) != 2:
        raise ValueError("bad threshold_range")

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    bmax_cutoff = float(bmax_cutoff)

    if not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff out of range")
    if lo > hi:
        raise ValueError("lo > hi")

    B = len(bin_edges) - 1

    # Validate bin_edges
    for i, e in enumerate(bin_edges):
        e = float(e)
        bin_edges[i] = e
        if not math.isfinite(e):
            raise ValueError("non-finite bin edge")
        if i > 0 and e <= bin_edges[i - 1]:
            raise ValueError("bin_edges not strictly increasing")

    # Validate tiles
    for tile in tiles:
        counts = tile['counts']
        if not isinstance(counts, list) or len(counts) != B:
            raise ValueError("counts length mismatch")
        for c in counts:
            cf = float(c)
            if cf < 0:
                raise ValueError("negative count")
            if not math.isfinite(cf):
                raise ValueError("non-finite count")
        vp = int(tile['valid_pixels'])
        tp = int(tile['tile_pixels'])
        if vp < 0 or tp <= 0 or vp > tp:
            raise ValueError("invalid pixel counts")

    # Bin centres
    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Valid candidate splits (based on threshold_range)
    valid_splits = []
    for s in range(B - 1):
        if lo <= bin_edges[s + 1] <= hi:
            valid_splits.append(s)

    # Per-tile Bmax
    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile['counts']]
        valid_pixels = int(tile['valid_pixels'])
        tile_pixels = int(tile['tile_pixels'])

        # Eligibility: 2 * valid_pixels >= tile_pixels
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        total_count = sum(counts)

        # Undefined histogram checks
        if total_count == 0:
            tile_bmax.append(None)
            continue
        if count_positive_bins(counts) < 2:
            tile_bmax.append(None)
            continue

        sigma_t_sq = compute_sigma_t_sq(counts, centers, total_count)

        best_eta = None
        for s in valid_splits:
            eta = compute_eta_for_split(counts, centers, s, total_count, sigma_t_sq)
            if eta is not None:
                if best_eta is None or eta > best_eta:
                    best_eta = eta

        if best_eta is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(best_eta)
            if best_eta > bmax_cutoff:
                selected_tiles.append(idx)

    # No selected tiles
    if len(selected_tiles) == 0:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    # Pool counts from selected tiles
    pooled_counts = [0.0] * B
    for idx in selected_tiles:
        for i in range(B):
            pooled_counts[i] += float(tiles[idx]['counts'][i])

    total_count = sum(pooled_counts)
    if total_count == 0 or count_positive_bins(pooled_counts) < 2:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    sigma_t_sq = compute_sigma_t_sq(pooled_counts, centers, total_count)

    # Evaluate all valid splits on pooled histogram
    defined_splits = []
    for s in valid_splits:
        eta = compute_eta_for_split(pooled_counts, centers, s, total_count, sigma_t_sq)
        if eta is not None:
            defined_splits.append((s, eta))

    if len(defined_splits) == 0:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    eta_max = max(eta for _, eta in defined_splits)

    # Choose smallest s with eta >= eta_max - 1e-12
    chosen_s = None
    chosen_eta = None
    for s, eta in defined_splits:
        if eta >= eta_max - 1e-12:
            chosen_s = s
            chosen_eta = eta
            break

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(chosen_s),
        'threshold': float(bin_edges[chosen_s + 1]),
        'criterion': float(chosen_eta),
    }


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        result = process(data)
    except Exception:
        result = {
            'status': 'INVALID_INPUT',
            'tile_bmax': None,
            'selected_tiles': None,
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
