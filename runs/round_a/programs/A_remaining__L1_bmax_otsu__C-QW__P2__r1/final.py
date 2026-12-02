import json
from pathlib import Path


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


def is_finite_number(x):
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    if x != x:  # NaN
        return False
    if x == float('inf') or x == float('-inf'):
        return False
    return True


def solve():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        write_invalid()
        return

    if not isinstance(data, dict):
        write_invalid()
        return

    try:
        bin_edges = data['bin_edges']
        tiles = data['tiles']
        bmax_cutoff = data['bmax_cutoff']
        threshold_range = data['threshold_range']
    except (KeyError, TypeError):
        write_invalid()
        return

    # Validate bin_edges
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        write_invalid()
        return
    for e in bin_edges:
        if not is_finite_number(e):
            write_invalid()
            return
    for i in range(len(bin_edges) - 1):
        if bin_edges[i] >= bin_edges[i + 1]:
            write_invalid()
            return

    B = len(bin_edges) - 1

    # Validate threshold_range
    if not isinstance(threshold_range, (list, tuple)) or len(threshold_range) != 2:
        write_invalid()
        return
    lo, hi = threshold_range[0], threshold_range[1]
    if not is_finite_number(lo) or not is_finite_number(hi):
        write_invalid()
        return
    if lo > hi:
        write_invalid()
        return

    # Validate bmax_cutoff
    if not is_finite_number(bmax_cutoff):
        write_invalid()
        return
    if not (0 < bmax_cutoff < 1):
        write_invalid()
        return

    # Validate tiles
    if not isinstance(tiles, list) or len(tiles) == 0:
        write_invalid()
        return

    for tile in tiles:
        if not isinstance(tile, dict):
            write_invalid()
            return
        try:
            counts = tile['counts']
            vp = tile['valid_pixels']
            tp = tile['tile_pixels']
        except (KeyError, TypeError):
            write_invalid()
            return

        if not isinstance(counts, list) or len(counts) != B:
            write_invalid()
            return
        for c in counts:
            if not is_finite_number(c):
                write_invalid()
                return
            if c < 0:
                write_invalid()
                return

        if not is_finite_number(vp) or not is_finite_number(tp):
            write_invalid()
            return
        if vp < 0 or tp <= 0 or vp > tp:
            write_invalid()
            return

    # Compute bin centres
    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Determine candidate splits: s = 0..B-2 where lo <= edge[s+1] <= hi
    candidate_splits = []
    for s in range(B - 1):
        if lo <= bin_edges[s + 1] <= hi:
            candidate_splits.append(s)

    def histogram_valid(counts):
        """Check total count > 0 and at least 2 bins have positive count."""
        total = sum(counts)
        if total == 0:
            return False
        pos_count = sum(1 for c in counts if c > 0)
        if pos_count < 2:
            return False
        return True

    def compute_eta(counts, s):
        """Compute eta(s). Returns None if the split is undefined."""
        N = sum(counts)
        N0 = sum(counts[i] for i in range(s + 1))
        N1 = N - N0

        if N0 == 0 or N1 == 0:
            return None

        mean = sum(counts[i] * centers[i] for i in range(B)) / N
        var = sum(counts[i] * (centers[i] - mean) ** 2 for i in range(B)) / N

        if var == 0:
            return None

        P0 = N0 / N
        P1 = N1 / N

        m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / N0
        m1 = sum(counts[i] * centers[i] for i in range(s + 1, B)) / N1

        eta = P0 * P1 * (m0 - m1) ** 2 / var
        return eta

    # Steps 1-3: Eligibility, Bmax, Selection
    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        counts = tile['counts']
        vp = tile['valid_pixels']
        tp = tile['tile_pixels']

        # Eligibility: 2 * valid_pixels >= tile_pixels
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        # Check histogram-level validity
        if not histogram_valid(counts):
            tile_bmax.append(None)
            continue

        # Compute Bmax over candidate splits
        bmax = None
        for s in candidate_splits:
            eta = compute_eta(counts, s)
            if eta is not None:
                if bmax is None or eta > bmax:
                    bmax = eta

        tile_bmax.append(bmax)

        # Selection: strictly greater than cutoff
        if bmax is not None and bmax > bmax_cutoff:
            selected_tiles.append(idx)

    # Steps 4-5: Pooling and Otsu
    if len(selected_tiles) == 0:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    # Pool counts bin by bin
    pooled = [0.0] * B
    for idx in selected_tiles:
        for i in range(B):
            pooled[i] += tiles[idx]['counts'][i]

    # Validate pooled histogram
    if not histogram_valid(pooled):
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    # Find Otsu split on pooled histogram
    best_eta = None
    etas = {}

    for s in candidate_splits:
        eta = compute_eta(pooled, s)
        if eta is not None:
            etas[s] = eta
            if best_eta is None or eta > best_eta:
                best_eta = eta

    if best_eta is None:
        write_result({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': selected_tiles,
            'split_index': None,
            'threshold': None,
            'criterion': None
        })
        return

    # Choose smallest s with eta(s) >= eta_max - 1e-12
    chosen_s = None
    for s in candidate_splits:
        if s in etas and etas[s] >= best_eta - 1e-12:
            chosen_s = s
            break

    write_result({
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': selected_tiles,
        'split_index': int(chosen_s),
        'threshold': float(bin_edges[chosen_s + 1]),
        'criterion': float(etas[chosen_s])
    })


if __name__ == '__main__':
    try:
        solve()
    except Exception:
        write_invalid()
