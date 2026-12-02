import json
import math
from pathlib import Path


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _as_int(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and math.isfinite(x) and x.is_integer():
        return int(x)
    return None


def parse_and_validate(data):
    if not isinstance(data, dict):
        raise ValueError('input must be a JSON object')
    for key in ('bin_edges', 'tiles', 'bmax_cutoff', 'threshold_range'):
        if key not in data:
            raise ValueError('missing required key: %s' % key)

    raw_edges = data['bin_edges']
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) < 2:
        raise ValueError('bin_edges must be a list with at least 2 entries')
    for e in raw_edges:
        if not _is_finite_number(e):
            raise ValueError('bin_edges must be finite numbers')
    edges = [float(e) for e in raw_edges]
    for a, b in zip(edges, edges[1:]):
        if not a < b:
            raise ValueError('bin_edges must be strictly increasing')
    n_bins = len(edges) - 1

    raw_tiles = data['tiles']
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError('tiles must be a non-empty list')
    tiles = []
    for raw in raw_tiles:
        if not isinstance(raw, dict):
            raise ValueError('each tile must be an object')
        for key in ('counts', 'valid_pixels', 'tile_pixels'):
            if key not in raw:
                raise ValueError('tile missing key: %s' % key)
        raw_counts = raw['counts']
        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) != n_bins:
            raise ValueError('counts length must equal number of bins')
        counts = []
        for c in raw_counts:
            if not _is_finite_number(c):
                raise ValueError('counts must be finite numbers')
            c = float(c)
            if c < 0.0:
                raise ValueError('counts must be non-negative')
            counts.append(c)
        valid_pixels = _as_int(raw['valid_pixels'])
        tile_pixels = _as_int(raw['tile_pixels'])
        if valid_pixels is None or tile_pixels is None:
            raise ValueError('pixel counts must be integers')
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError('pixel counts out of range')
        tiles.append((counts, valid_pixels, tile_pixels))

    cutoff = data['bmax_cutoff']
    if not _is_finite_number(cutoff) or not (0.0 < float(cutoff) < 1.0):
        raise ValueError('bmax_cutoff must be strictly between 0 and 1')

    raw_range = data['threshold_range']
    if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
        raise ValueError('threshold_range must have exactly 2 entries')
    lo, hi = raw_range
    if not _is_finite_number(lo) or not _is_finite_number(hi):
        raise ValueError('threshold_range must be finite numbers')
    lo, hi = float(lo), float(hi)
    if lo > hi:
        raise ValueError('threshold_range lo must be <= hi')

    return edges, tiles, float(cutoff), lo, hi


def candidate_etas(counts, centers, edges, lo, hi):
    """Return a list of (s, eta) for defined candidate splits, or None if the
    whole-histogram eta is undefined (total count 0 or fewer than two bins with
    a positive count)."""
    n = len(counts)
    total = 0.0
    positive_bins = 0
    for c in counts:
        total += c
        if c > 0.0:
            positive_bins += 1
    if total <= 0.0 or positive_bins < 2:
        return None

    # Prefix sums of counts and count-weighted centres.
    w = [0.0] * (n + 1)
    wm = [0.0] * (n + 1)
    for i in range(n):
        w[i + 1] = w[i] + counts[i]
        wm[i + 1] = wm[i] + counts[i] * centers[i]

    mean = wm[n] / total
    sigma2 = 0.0
    for i in range(n):
        if counts[i] > 0.0:
            d = centers[i] - mean
            sigma2 += counts[i] * d * d
    sigma2 /= total
    if sigma2 <= 0.0:
        return None

    out = []
    for s in range(n - 1):
        edge = edges[s + 1]
        if edge < lo or edge > hi:
            continue
        w0 = w[s + 1]
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue  # candidate undefined: a class has zero total count
        m0 = wm[s + 1] / w0
        m1 = (wm[n] - wm[s + 1]) / w1
        d = m0 - m1
        eta = (w0 / total) * (w1 / total) * d * d / sigma2
        out.append((s, eta))
    return out


def invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }


def no_bimodal_result(tile_bmax):
    return {
        'status': 'NO_BIMODAL_TILE',
        'tile_bmax': tile_bmax,
        'selected_tiles': [],
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }


def solve(data):
    edges, tiles, cutoff, lo, hi = parse_and_validate(data)
    n_bins = len(edges) - 1
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]

    # Per-tile Bmax.
    tile_bmax = []
    selected = []
    for idx, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)  # ineligible
            continue
        etas = candidate_etas(counts, centers, edges, lo, hi)
        if etas is None or len(etas) == 0:
            tile_bmax.append(None)
            continue
        bmax = max(eta for _, eta in etas)
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(idx)

    if not selected:
        return no_bimodal_result(tile_bmax)

    # Pool counts of selected tiles bin by bin.
    pooled = [0.0] * n_bins
    for idx in selected:
        counts = tiles[idx][0]
        for i in range(n_bins):
            pooled[i] += counts[i]

    pooled_etas = candidate_etas(pooled, centers, edges, lo, hi)
    if pooled_etas is None or len(pooled_etas) == 0:
        # Cannot occur when a tile was selected; defensive fallback.
        return no_bimodal_result(tile_bmax)

    eta_max = max(eta for _, eta in pooled_etas)
    split_index, criterion = None, None
    for s, eta in pooled_etas:  # ascending s
        if eta >= eta_max - 1e-12:
            split_index = int(s)
            criterion = float(eta)
            break

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(i) for i in selected],
        'split_index': split_index,
        'threshold': float(edges[split_index + 1]),
        'criterion': criterion,
    }


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
    except Exception:
        result = invalid_result()
    else:
        try:
            result = solve(data)
        except Exception:
            result = invalid_result()

    # Guarantee plain Python types and no NaN/Infinity.
    def clean(v):
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, int):
            return int(v)
        if isinstance(v, float):
            f = float(v)
            if not math.isfinite(f):
                raise ValueError('non-finite value in result')
            return f
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        raise TypeError('unexpected type in result')

    try:
        result = {
            'status': result['status'],
            'tile_bmax': clean(result['tile_bmax']),
            'selected_tiles': clean(result['selected_tiles']),
            'split_index': clean(result['split_index']),
            'threshold': clean(result['threshold']),
            'criterion': clean(result['criterion']),
        }
    except Exception:
        result = invalid_result()

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
