import json
import numpy as np


def eta_all(counts, x, cand):
    # returns array of eta for candidate splits (nan where undefined), or None if hist undefined
    total = counts.sum()
    if not total > 0 or np.count_nonzero(counts > 0) < 2:
        return None
    mean = (counts * x).sum() / total
    var = (counts * (x - mean) ** 2).sum() / total
    if not var > 0:
        return None
    cc = np.cumsum(counts)
    cm = np.cumsum(counts * (x - mean))  # centred; differences invariant
    out = np.full(len(cand), np.nan)
    for k, s in enumerate(cand):
        c0 = cc[s]
        c1 = total - c0
        if c0 <= 0 or c1 <= 0:
            continue
        s0 = cm[s]
        s1 = cm[-1] - s0
        m0 = s0 / c0
        m1 = s1 / c1
        out[k] = (c0 / total) * (c1 / total) * (m0 - m1) ** 2 / var
    return out


def write(obj):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(obj, f)


def invalid():
    write({"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
           "split_index": None, "threshold": None, "criterion": None})


def main():
    try:
        with open("input.json", encoding="utf-8") as f:
            d = json.load(f)
        edges = np.array(d["bin_edges"], dtype=float)
        B = len(edges) - 1
        tiles = d["tiles"]
        cutoff = float(d["bmax_cutoff"])
        lo, hi = d["threshold_range"]
        if B < 1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            return invalid()
        cl = []
        for t in tiles:
            c = np.array(t["counts"], dtype=float)
            if c.shape != (B,) or not np.all(np.isfinite(c)) or np.any(c < 0):
                return invalid()
            vp, tp = t["valid_pixels"], t["tile_pixels"]
            if vp > tp or vp < 0 or tp <= 0:
                return invalid()
            cl.append(c)
    except Exception:
        return invalid()

    x = (edges[:-1] + edges[1:]) / 2
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bmax = []
    sel = []
    for i, t in enumerate(tiles):
        val = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"] and cand:
            e = eta_all(cl[i], x, cand)
            if e is not None and np.any(~np.isnan(e)):
                val = float(np.nanmax(e))
        bmax.append(val)
        if val is not None and val > cutoff:
            sel.append(i)
    if not sel:
        return write({"status": "NO_BIMODAL_TILE", "tile_bmax": bmax, "selected_tiles": [],
                      "split_index": None, "threshold": None, "criterion": None})
    pooled = np.sum([cl[i] for i in sel], axis=0)
    e = eta_all(pooled, x, cand) if cand else None
    if e is None or np.all(np.isnan(e)):
        return write({"status": "NO_BIMODAL_TILE", "tile_bmax": bmax, "selected_tiles": [],
                      "split_index": None, "threshold": None, "criterion": None})
    m = np.nanmax(e)
    k = next(j for j in range(len(cand)) if not np.isnan(e[j]) and e[j] >= m - 1e-12)
    s = cand[k]
    write({"status": "OK", "tile_bmax": bmax, "selected_tiles": sel,
           "split_index": int(s), "threshold": float(edges[s + 1]),
           "criterion": float(e[k])})


main()
