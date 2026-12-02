import json
from pathlib import Path
import numpy as np


def eta_all(counts, x, splits):
    """Return list of eta (or None) for each split in splits."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts > 0) < 2:
        return [None] * len(splits)
    mu = (counts * x).sum() / total
    var = (counts * (x - mu) ** 2).sum() / total
    if var <= 0:
        return [None] * len(splits)
    cc = np.cumsum(counts)
    cx = np.cumsum(counts * x)
    out = []
    for s in splits:
        n0 = cc[s]
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            out.append(None)
            continue
        m0 = cx[s] / n0
        m1 = (cx[-1] - cx[s]) / n1
        p0 = n0 / total
        p1 = n1 / total
        out.append(float(p0 * p1 * (m0 - m1) ** 2 / var))
    return out


def invalid():
    return {"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
            "split_index": None, "threshold": None, "criterion": None}


def solve(data):
    edges = np.asarray(data["bin_edges"], dtype=float)
    B = len(edges) - 1
    tiles = data["tiles"]
    cutoff = float(data["bmax_cutoff"])
    lo, hi = data["threshold_range"]
    if B < 1:
        return invalid()
    for t in tiles:
        c = t["counts"]
        if len(c) != B or any(v < 0 for v in c):
            return invalid()
        if t["valid_pixels"] > t["tile_pixels"] or t["valid_pixels"] < 0 or t["tile_pixels"] <= 0:
            return invalid()
    x = (edges[:-1] + edges[1:]) / 2
    splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bmax = []
    selected = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        b = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            etas = [e for e in eta_all(t["counts"], x, splits) if e is not None]
            if etas:
                b = max(etas)
        bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(i)
            pooled += np.asarray(t["counts"], dtype=float)
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": bmax, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    etas = eta_all(pooled, x, splits)
    defined = [(s, e) for s, e in zip(splits, etas) if e is not None]
    if not defined:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": bmax, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    emax = max(e for _, e in defined)
    for s, e in defined:
        if e >= emax - 1e-12:
            return {"status": "OK", "tile_bmax": bmax, "selected_tiles": selected,
                    "split_index": int(s), "threshold": float(edges[s + 1]),
                    "criterion": float(e)}


if __name__ == "__main__":
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        res = solve(data)
    except (KeyError, TypeError, ValueError):
        res = invalid()
    Path("result.json").write_text(json.dumps(res, allow_nan=False), encoding="utf-8")
