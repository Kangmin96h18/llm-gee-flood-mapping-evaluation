import json
import math
import numpy as np


def eta_all(counts, x, cands):
    # returns dict s -> eta for defined candidates, or None if the histogram is undefined
    total = counts.sum()
    if not total > 0 or np.count_nonzero(counts > 0) < 2:
        return None
    mean = (counts * x).sum() / total
    var = (counts * (x - mean) ** 2).sum() / total
    if not var > 0:
        return None
    cw = np.cumsum(counts)
    cwx = np.cumsum(counts * (x - mean))  # shifted for stability
    res = {}
    for s in cands:
        n0 = cw[s]
        n1 = total - n0
        if not (n0 > 0 and n1 > 0):
            continue
        s0 = cwx[s]
        s1 = cwx[-1] - s0
        m0 = s0 / n0
        m1 = s1 / n1
        p0 = n0 / total
        p1 = n1 / total
        res[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return res


def invalid():
    return {"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
            "split_index": None, "threshold": None, "criterion": None}


def solve(d):
    try:
        edges = np.array(d["bin_edges"], dtype=float)
        B = len(edges) - 1
        if B < 1 or np.any(np.diff(edges) <= 0) or not np.all(np.isfinite(edges)):
            return invalid()
        tiles = d["tiles"]
        cutoff = float(d["bmax_cutoff"])
        lo, hi = d["threshold_range"]
        tc = []
        for t in tiles:
            c = np.array(t["counts"], dtype=float)
            if c.shape != (B,) or np.any(c < 0) or not np.all(np.isfinite(c)):
                return invalid()
            if t["valid_pixels"] > t["tile_pixels"] or t["valid_pixels"] < 0 or t["tile_pixels"] <= 0:
                return invalid()
            tc.append(c)
    except Exception:
        return invalid()

    x = (edges[:-1] + edges[1:]) / 2
    cands = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bm = []
    sel = []
    for i, t in enumerate(tiles):
        v = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            r = eta_all(tc[i], x, cands)
            if r:
                v = float(max(r.values()))
        bm.append(v)
        if v is not None and v > cutoff:
            sel.append(i)
    out = {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
           "split_index": None, "threshold": None, "criterion": None}
    if not sel:
        return out
    pooled = np.zeros(B)
    for i in sel:
        pooled += tc[i]
    r = eta_all(pooled, x, cands)
    if not r:
        out["status"] = "NO_BIMODAL_TILE"
        return out
    mx = max(r.values())
    s = min(k for k, v in r.items() if v >= mx - 1e-12)
    out["status"] = "OK"
    out["selected_tiles"] = sel
    out["split_index"] = int(s)
    out["threshold"] = float(edges[s + 1])
    out["criterion"] = float(r[s])
    return out


def main():
    with open("input.json", encoding="utf-8") as f:
        d = json.load(f)
    out = solve(d)
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


main()
