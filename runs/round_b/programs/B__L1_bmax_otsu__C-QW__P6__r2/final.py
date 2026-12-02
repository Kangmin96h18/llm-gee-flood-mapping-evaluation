
import json
import math
from pathlib import Path


def is_finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return None


def parse_input(data):
    """Return (edges, tiles, cutoff, lo, hi) or None if the input is invalid."""
    if not isinstance(data, dict):
        return None

    edges = data.get('bin_edges')
    tiles = data.get('tiles')
    cutoff = data.get('bmax_cutoff')
    trange = data.get('threshold_range')

    if not isinstance(edges, list) or len(edges) < 2:
        return None
    for e in edges:
        if not is_finite_number(e):
            return None
    for i in range(len(edges) - 1):
        if not (float(edges[i]) < float(edges[i + 1])):
            return None
    n_bins = len(edges) - 1

    if not is_finite_number(cutoff) or not (0.0 < float(cutoff) < 1.0):
        return None

    if not isinstance(trange, (list, tuple)) or len(trange) != 2:
        return None
    lo, hi = trange
    if not is_finite_number(lo) or not is_finite_number(hi):
        return None
    lo = float(lo)
    hi = float(hi)
    if lo > hi:
        return None

    if not isinstance(tiles, list) or len(tiles) == 0:
        return None

    parsed_tiles = []
    for t in tiles:
        if not isinstance(t, dict):
            return None
        counts = t.get('counts')
        if not isinstance(counts, list) or len(counts) != n_bins:
            return None
        cvals = []
        for c in counts:
            if not is_finite_number(c) or float(c) < 0.0:
                return None
            cvals.append(float(c))
        vp = as_int(t.get('valid_pixels'))
        tp = as_int(t.get('tile_pixels'))
        if vp is None or tp is None:
            return None
        if tp <= 0 or vp < 0 or vp > tp:
            return None
        parsed_tiles.append((cvals, vp, tp))

    return [float(e) for e in edges], parsed_tiles, float(cutoff), lo, hi


def eta_list(counts, centres, edges, lo, hi):
    """Per-candidate-split eta values; None entries are undefined candidates.

    Returns None when the whole histogram has undefined eta (total count 0 or
    fewer than two bins with positive count, or a degenerate zero variance).
    """
    n_bins = len(counts)
    total = sum(counts)
    if total <= 0.0:
        return None
    positive_bins = 0
    for c in counts:
        if c > 0.0:
            positive_bins += 1
            if positive_bins >= 2:
                break
    if positive_bins < 2:
        return None

    # Prefix sums of counts and count-weighted centres for splits s = 0..B-2.
    cum_c = []
    cum_x = []
    run_c = 0.0
    run_x = 0.0
    for i in range(n_bins - 1):
        run_c += counts[i]
        run_x += counts[i] * centres[i]
        cum_c.append(run_c)
        cum_x.append(run_x)

    total_x = 0.0
    for i in range(n_bins):
        total_x += counts[i] * centres[i]
    mean_total = total_x / total

    var_total = 0.0
    for i in range(n_bins):
        d = centres[i] - mean_total
        var_total += counts[i] * d * d
    var_total /= total
    if not (var_total > 0.0) or not math.isfinite(var_total):
        return None

    etas = []
    for s in range(n_bins - 1):
        edge = edges[s + 1]
        if edge < lo or edge > hi:
            etas.append(None)
            continue
        c0 = cum_c[s]
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            etas.append(None)
            continue
        m0 = cum_x[s] / c0
        m1 = (total_x - cum_x[s]) / c1
        p0 = c0 / total
        p1 = c1 / total
        d = m0 - m1
        eta = p0 * p1 * d * d / var_total
        if not math.isfinite(eta):
            etas.append(None)
            continue
        etas.append(eta)
    return etas


def solve(edges, tiles, cutoff, lo, hi):
    n_bins = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n_bins)]

    tile_bmax = []
    selected = []
    pooled = None

    for idx, (counts, vp, tp) in enumerate(tiles):
        # Eligibility: at least half of the tile pixels are valid.
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue
        etas = eta_list(counts, centres, edges, lo, hi)
        bmax = None
        if etas is not None:
            for eta in etas:
                if eta is not None and (bmax is None or eta > bmax):
                    bmax = eta
        tile_bmax.append(None if bmax is None else float(bmax))
        if bmax is not None and bmax > cutoff:
            selected.append(idx)
            if pooled is None:
                pooled = list(counts)
            else:
                for i in range(n_bins):
                    pooled[i] += counts[i]

    if not selected or pooled is None:
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    etas = eta_list(pooled, centres, edges, lo, hi)
    eta_max = None
    if etas is not None:
        for eta in etas:
            if eta is not None and (eta_max is None or eta > eta_max):
                eta_max = eta

    split_index = None
    criterion = None
    if eta_max is not None:
        for s, eta in enumerate(etas):
            if eta is not None and eta >= eta_max - 1e-12:
                split_index = s
                criterion = eta
                break

    if split_index is None:
        # Cannot occur for a non-empty selection (each selected tile guarantees
        # a defined pooled candidate), but stay safe instead of crashing.
        return {
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': tile_bmax,
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        }

    return {
        'status': 'OK',
        'tile_bmax': tile_bmax,
        'selected_tiles': [int(i) for i in selected],
        'split_index': int(split_index),
        'threshold': float(edges[split_index + 1]),
        'criterion': float(criterion),
    }


def invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        parsed = parse_input(data)
        if parsed is None:
            result = invalid_result()
        else:
            edges, tiles, cutoff, lo, hi = parsed
            result = solve(edges, tiles, cutoff, lo, hi)
    except Exception:
        result = invalid_result()

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
