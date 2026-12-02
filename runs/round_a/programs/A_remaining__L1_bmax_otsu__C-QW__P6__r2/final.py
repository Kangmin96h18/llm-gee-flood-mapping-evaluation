import json
import math
from pathlib import Path


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _invalid_result():
    return {
        'status': 'INVALID_INPUT',
        'tile_bmax': None,
        'selected_tiles': None,
        'split_index': None,
        'threshold': None,
        'criterion': None,
    }


def _write(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


def _validate(data):
    if not isinstance(data, dict):
        return False
    edges = data.get('bin_edges')
    tiles = data.get('tiles')
    cutoff = data.get('bmax_cutoff')
    trange = data.get('threshold_range')
    if not isinstance(edges, (list, tuple)) or len(edges) < 2:
        return False
    for e in edges:
        if not _is_finite_number(e):
            return False
    for i in range(len(edges) - 1):
        if not (edges[i + 1] > edges[i]):
            return False
    b = len(edges) - 1
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        return False
    if not _is_finite_number(cutoff) or not (0.0 < float(cutoff) < 1.0):
        return False
    if not isinstance(trange, (list, tuple)) or len(trange) != 2:
        return False
    if not _is_finite_number(trange[0]) or not _is_finite_number(trange[1]):
        return False
    if float(trange[0]) > float(trange[1]):
        return False
    for t in tiles:
        if not isinstance(t, dict):
            return False
        counts = t.get('counts')
        vp = t.get('valid_pixels')
        tp = t.get('tile_pixels')
        if not isinstance(counts, (list, tuple)) or len(counts) != b:
            return False
        for c in counts:
            if not _is_finite_number(c) or c < 0:
                return False
        if not _is_finite_number(vp) or not _is_finite_number(tp):
            return False
        if not (float(tp) > 0.0):
            return False
        if not (0.0 <= float(vp) <= float(tp)):
            return False
    return True


def eta_candidates(counts, centers, cand_s):
    """Defined candidate splits [(s, eta), ...] for one histogram, ascending in s.

    Returns [] when the histogram's eta is undefined (total count 0 or fewer
    than two bins with positive count).
    """
    n = len(counts)
    total = math.fsum(counts)
    if total <= 0.0:
        return []
    positive_bins = 0
    for c in counts:
        if c > 0.0:
            positive_bins += 1
    if positive_bins < 2:
        return []
    # Prefix sums of counts and count-weighted centres.
    pre_w = [0.0] * (n + 1)
    pre_x = [0.0] * (n + 1)
    for i in range(n):
        pre_w[i + 1] = pre_w[i] + counts[i]
        pre_x[i + 1] = pre_x[i] + counts[i] * centers[i]
    mean = pre_x[n] / total
    var = math.fsum(counts[i] * (centers[i] - mean) ** 2 for i in range(n)) / total
    if var <= 0.0:
        return []
    out = []
    for s in cand_s:
        w0 = pre_w[s + 1]
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        m0 = pre_x[s + 1] / w0
        m1 = (pre_x[n] - pre_x[s + 1]) / w1
        eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / var
        out.append((s, eta))
    return out


def run():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    if not _validate(data):
        _write(_invalid_result())
        return

    edges = [float(e) for e in data['bin_edges']]
    b = len(edges) - 1
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(b)]
    lo = float(data['threshold_range'][0])
    hi = float(data['threshold_range'][1])
    cutoff = float(data['bmax_cutoff'])
    cand_s = [s for s in range(b - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax = []
    selected = []
    pooled = [0.0] * b
    for i, tile in enumerate(data['tiles']):
        counts = [float(c) for c in tile['counts']]
        valid_pixels = float(tile['valid_pixels'])
        tile_pixels = float(tile['tile_pixels'])
        bmax = None
        if 2.0 * valid_pixels >= tile_pixels:  # eligibility
            cands = eta_candidates(counts, centers, cand_s)
            if cands:
                bmax = max(pair[1] for pair in cands)
        tile_bmax.append(bmax)
        if bmax is not None and bmax > cutoff:
            selected.append(i)
            for j in range(b):
                pooled[j] += counts[j]

    if not selected:
        _write({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        })
        return

    cands = eta_candidates(pooled, centers, cand_s)
    if not cands:
        # Cannot occur for a validly selected pool, but stay structured.
        _write({
            'status': 'NO_BIMODAL_TILE',
            'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
            'selected_tiles': [],
            'split_index': None,
            'threshold': None,
            'criterion': None,
        })
        return

    eta_max = max(pair[1] for pair in cands)
    split_index, criterion = None, None
    for s, eta in cands:  # ascending s -> smallest s with eta >= eta_max - 1e-12
        if eta >= eta_max - 1e-12:
            split_index, criterion = s, eta
            break

    _write({
        'status': 'OK',
        'tile_bmax': [None if v is None else float(v) for v in tile_bmax],
        'selected_tiles': [int(i) for i in selected],
        'split_index': int(split_index),
        'threshold': float(edges[split_index + 1]),
        'criterion': float(criterion),
    })


if __name__ == '__main__':
    try:
        run()
    except Exception:
        try:
            _write(_invalid_result())
        except Exception:
            pass
