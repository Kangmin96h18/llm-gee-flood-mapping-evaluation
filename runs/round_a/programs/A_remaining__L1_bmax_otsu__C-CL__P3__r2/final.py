import json
from pathlib import Path
import numpy as np


def etas(counts, x, cand):
    """Return dict s->eta for defined candidates, or {} if undefined."""
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts > 0) < 2:
        return {}
    mean = (counts * x).sum() / total
    d = x - mean
    var = (counts * d * d).sum() / total
    if var <= 0:
        return {}
    cum = np.cumsum(counts)
    cumw = np.cumsum(counts * d)
    out = {}
    for s in cand:
        c0 = cum[s]
        c1 = total - c0
        if c0 <= 0 or c1 <= 0:
            continue
        p0 = c0 / total
        p1 = c1 / total
        m0 = cumw[s] / c0
        m1 = (-cumw[s]) / c1  # total weighted deviation sums to zero
        out[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return out


def invalid():
    return {"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
            "split_index": None, "threshold": None, "criterion": None}


def run(data):
    edges = np.array(data["bin_edges"], dtype=float)
    B = len(edges) - 1
    if B < 1:
        return invalid()
    tiles = data["tiles"]
    for t in tiles:
        if len(t["counts"]) != B:
            return invalid()
        if any(c < 0 for c in t["counts"]):
            return invalid()
        if t["valid_pixels"] > t["tile_pixels"] or t["valid_pixels"] < 0:
            return invalid()
    cutoff = float(data["bmax_cutoff"])
    lo, hi = data["threshold_range"]
    x = (edges[:-1] + edges[1:]) / 2
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bm = []
    sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        val = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            c = np.array(t["counts"], dtype=float)
            e = etas(c, x, cand)
            if e:
                val = float(max(e.values()))
        bm.append(val)
        if val is not None and val > cutoff:
            sel.append(i)
            pooled += np.array(t["counts"], dtype=float)
    res = {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
           "split_index": None, "threshold": None, "criterion": None}
    if not sel:
        return res
    e = etas(pooled, x, cand)
    if not e:
        return res
    mx = max(e.values())
    s = min(k for k, v in e.items() if v >= mx - 1e-12)
    res.update(status="OK", selected_tiles=sel, split_index=int(s),
               threshold=float(edges[s + 1]), criterion=float(e[s]))
    return res


if __name__ == "__main__":
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = run(data)
    except (KeyError, TypeError, ValueError):
        result = invalid()
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
