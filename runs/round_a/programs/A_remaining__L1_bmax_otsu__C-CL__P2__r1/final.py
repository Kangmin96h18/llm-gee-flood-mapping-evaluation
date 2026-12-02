import json
from pathlib import Path
import numpy as np


def eta_all(counts, x, splits):
    """Return list of eta values (None if undefined) for the given splits."""
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts > 0) < 2:
        return [None] * len(splits)
    mu = (counts * x).sum() / total
    var = (counts * (x - mu) ** 2).sum() / total
    if var <= 0:
        return [None] * len(splits)
    out = []
    for s in splits:
        c0 = counts[:s + 1].sum()
        c1 = counts[s + 1:].sum()
        if c0 <= 0 or c1 <= 0:
            out.append(None)
            continue
        m0 = (counts[:s + 1] * x[:s + 1]).sum() / c0
        m1 = (counts[s + 1:] * x[s + 1:]).sum() / c1
        p0 = c0 / total
        p1 = c1 / total
        out.append(float(p0 * p1 * (m0 - m1) ** 2 / var))
    return out


def write(obj):
    Path('result.json').write_text(json.dumps(obj, allow_nan=False), encoding='utf-8')


def invalid():
    write({'status': 'INVALID_INPUT', 'tile_bmax': None, 'selected_tiles': None,
           'split_index': None, 'threshold': None, 'criterion': None})


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(data['bin_edges'], dtype=float)
        B = len(edges) - 1
        tiles = data['tiles']
        cutoff = float(data['bmax_cutoff'])
        lo, hi = data['threshold_range']
        if B < 1:
            return invalid()
        tcounts = []
        for t in tiles:
            c = np.array(t['counts'], dtype=float)
            if c.shape != (B,) or np.any(c < 0) or not np.all(np.isfinite(c)):
                return invalid()
            if t['valid_pixels'] > t['tile_pixels'] or t['valid_pixels'] < 0 or t['tile_pixels'] <= 0:
                return invalid()
            tcounts.append(c)
    except Exception:
        return invalid()

    x = (edges[:-1] + edges[1:]) / 2
    splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    bmax = []
    selected = []
    for i, t in enumerate(tiles):
        val = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            es = [e for e in eta_all(tcounts[i], x, splits) if e is not None]
            if es:
                val = max(es)
        bmax.append(val)
        if val is not None and val > cutoff:
            selected.append(i)

    if not selected:
        write({'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax, 'selected_tiles': [],
               'split_index': None, 'threshold': None, 'criterion': None})
        return

    pooled = np.zeros(B)
    for i in selected:
        pooled += tcounts[i]
    es = eta_all(pooled, x, splits)
    defined = [(s, e) for s, e in zip(splits, es) if e is not None]
    if not defined:
        write({'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax, 'selected_tiles': [],
               'split_index': None, 'threshold': None, 'criterion': None})
        return
    emax = max(e for _, e in defined)
    for s, e in defined:
        if e >= emax - 1e-12:
            write({'status': 'OK', 'tile_bmax': bmax, 'selected_tiles': selected,
                   'split_index': int(s), 'threshold': float(edges[s + 1]),
                   'criterion': float(e)})
            return


if __name__ == '__main__':
    main()
