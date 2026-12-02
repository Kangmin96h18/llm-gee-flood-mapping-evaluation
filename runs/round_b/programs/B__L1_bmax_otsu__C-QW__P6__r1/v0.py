import json
import math
from pathlib import Path


def _is_finite_number(v):
    """True for plain int/float values that are finite (bools excluded)."""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    return False


def _invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }


def _no_bimodal_result(tile_bmax):
    return {
        'status': 'NO_BIMODAL_TILE',
        'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
        'selected_tiles': [],
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }


def _validate(data):
    """Return (edges, tiles, cutoff, lo, hi) or None if the input is invalid."""
    if not isinstance(data, dict):
        return None
    for key in ('bin_edges', 'tiles', 'bmax_cutoff', 'threshold_range'):
        if key not in data:
            return None

    raw_edges = data['bin_edges']
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) < 2:
        return None
    for e in raw_edges:
        if not _is_finite_number(e):
            return None
    edges = [float(e) for e in raw_edges]
    for i in range(len(edges) - 1):
        if not edges[i] < edges[i + 1]:
            return None

    cutoff = data['bmax_cutoff']
    if not _is_finite_number(cutoff):
        return None
    cutoff = float(cutoff)
    if not (0.0 < cutoff < 1.0):
        return None

    tr = data['threshold_range']
    if not isinstance(tr, (list, tuple)) or len(tr) != 2:
        return None
    if not all(_is_finite_number(t) for t in tr):
        return None
    lo, hi = float(tr[0]), float(tr[1])
    if lo > hi:
        return None

    raw_tiles = data['tiles']
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        return None

    B = len(edges) - 1
    tiles = []
    for tile in raw_tiles:
        if not isinstance(tile, dict):
            return None
        for key in ('counts', 'valid_pixels', 'tile_pixels'):
            if key not in tile:
                return None
        raw_counts = tile['counts']
        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) != B:
            return None
        counts = []
        for c in raw_counts:
            if not _is_finite_number(c):
                return None
            c = float(c)
            if c < 0.0:
                return None
            counts.append(c)
        vp = tile['valid_pixels']
        tp = tile['tile_pixels']
        if not _is_finite_number(vp) or not _is_finite_number(tp):
            return None
        vf = float(vp)
        tf = float(tp)
        if not vf.is_integer() or not tf.is_integer():
            return None
        vp = int(vf)
        tp = int(tf)
        if tp <= 0 or vp < 0 or vp > tp:
            return None
        tiles.append((counts, vp, tp))

    return edges, tiles, cutoff, lo, hi


def _etas(counts, centers, candidates):
    """Dict {split_index: eta} for defined candidate splits, or None.

    None means the whole histogram's eta is undefined (total count zero or
    fewer than two positive bins) or no candidate split is defined.
    """
    total = math.fsum(counts)
    if not total > 0.0:
        return None
    positive_bins = sum(1 for c in counts if c > 0.0)
    if positive_bins < 2:
        return None
    mu_total = math.fsum(c * x for c, x in zip(counts, centers))
    mean = mu_total / total
    sigma2 = math.fsum(c * (x - mean) * (x - mean)
                       for c, x in zip(counts, centers)) / total
    if not sigma2 > 0.0:
        return None

    cand = set(candidates)
    out = {}
    w0 = 0.0
    mu0 = 0.0
    for s in range(len(counts) - 1):
        w0 += counts[s]
        mu0 += counts[s] * centers[s]
        if s in cand:
            w1 = total - w0
            if w0 > 0.0 and w1 > 0.0:
                m0 = mu0 / w0
                m1 = (mu_total - mu0) / w1
                out[s] = (w0 / total) * (w1 / total) * (m0 - m1) * (m0 - m1) / sigma2
    return out if out else None


def _solve(data):
    parsed = _validate(data)
    if parsed is None:
        return _invalid_result()
    edges, tiles, cutoff, lo, hi = parsed

    B = len(edges) - 1
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
    candidates = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax = []
    selected = []
    for idx, (counts, vp, tp) in enumerate(tiles):
        bmax = None
        if 2 * vp >= tp:  # eligible: at least half the pixels are valid
            etas = _etas(counts, centers, candidates)
            if etas:
                bmax = max(etas.values())
        tile_bmax.append(bmax)
        if bmax is not None and bmax > cutoff:
            selected.append(idx)

    if not selected:
        return _no_bimodal_result(tile_bmax)

    pooled = [0.0] * B
    for idx in selected:
        counts = tiles[idx][0]
        for i in range(B):
            pooled[i] += counts[i]

    etas = _etas(pooled, centers, candidates)
    if not etas:
        return _no_bimodal_result(tile_bmax)

    best = max(etas.values())
    split = None
    for s in candidates:  # ascending; smallest s within 1e-12 of the max
        if s in etas and etas[s] >= best - 1e-12:
            split = s
            break
    if split is None:
        return _no_bimodal_result(tile_bmax)

    return {
        'status': 'OK',
        'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
        'selected_tiles': [int(i) for i in selected],
        'split_index': int(split),
        'threshold': float(edges[split + 1]),
        'criterion': float(etas[split]),
    }


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        result = _solve(data)
    except Exception:
        result = _invalid_result()
    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
