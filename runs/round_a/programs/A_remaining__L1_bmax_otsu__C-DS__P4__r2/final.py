import json
import math
import sys

import numpy as np


class InvalidInput(Exception):
    pass


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def is_intlike(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    if isinstance(v, float) and math.isfinite(v) and float(v).is_integer():
        return True
    return False


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def validate(data):
    if not isinstance(data, dict):
        raise InvalidInput("top level not an object")
    for key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if key not in data:
            raise InvalidInput("missing key: " + key)

    edges = data["bin_edges"]
    if not isinstance(edges, list) or len(edges) < 2:
        raise InvalidInput("bad bin_edges")
    for e in edges:
        if not is_num(e):
            raise InvalidInput("non-numeric edge")
    edges_f = [float(e) for e in edges]
    for a, b in zip(edges_f[:-1], edges_f[1:]):
        if not (b > a):
            raise InvalidInput("bin_edges not strictly increasing")

    nbins = len(edges_f) - 1

    tiles = data["tiles"]
    if not isinstance(tiles, list) or len(tiles) == 0:
        raise InvalidInput("bad tiles")

    clean_tiles = []
    for t in tiles:
        if not isinstance(t, dict):
            raise InvalidInput("tile not object")
        for key in ("counts", "valid_pixels", "tile_pixels"):
            if key not in t:
                raise InvalidInput("tile missing " + key)
        counts = t["counts"]
        if not isinstance(counts, list) or len(counts) != nbins:
            raise InvalidInput("counts length mismatch")
        for c in counts:
            if not is_num(c):
                raise InvalidInput("non-numeric count")
            if float(c) < 0.0:
                raise InvalidInput("negative count")
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if not is_intlike(vp) or not is_intlike(tp):
            raise InvalidInput("pixel counts not integers")
        vp = int(vp)
        tp = int(tp)
        if tp <= 0:
            raise InvalidInput("tile_pixels must be positive")
        if vp < 0:
            raise InvalidInput("negative valid_pixels")
        if vp > tp:
            raise InvalidInput("valid_pixels greater than tile_pixels")
        clean_tiles.append({
            "counts": [float(c) for c in counts],
            "valid_pixels": vp,
            "tile_pixels": tp,
        })

    cutoff = data["bmax_cutoff"]
    if not is_num(cutoff):
        raise InvalidInput("bad bmax_cutoff")
    cutoff = float(cutoff)
    if not (0.0 < cutoff < 1.0):
        raise InvalidInput("bmax_cutoff out of range")

    tr = data["threshold_range"]
    if not isinstance(tr, list) or len(tr) != 2:
        raise InvalidInput("bad threshold_range")
    for v in tr:
        if not is_num(v):
            raise InvalidInput("bad threshold_range entry")
    lo, hi = float(tr[0]), float(tr[1])
    if not (lo <= hi):
        raise InvalidInput("threshold_range lo > hi")

    return edges_f, clean_tiles, cutoff, lo, hi


def candidate_splits(edges, lo, hi):
    nbins = len(edges) - 1
    out = []
    for s in range(0, nbins - 1):
        edge = edges[s + 1]
        if lo <= edge <= hi:
            out.append(s)
    return out


def tile_bmax(counts, x, cand, total, npos, var):
    """Maximum eta over defined candidate splits, or None."""
    if total <= 0.0 or npos < 2:
        return None
    if not math.isfinite(var) or var <= 0.0:
        return None
    c = np.asarray(counts, dtype=np.float64)
    v = c * x
    pref_c = np.cumsum(c)
    pref_v = np.cumsum(v)
    s_tot = pref_v[-1]
    best = None
    ctot = total
    for s in cand:
        c0 = float(pref_c[s])
        if c0 <= 0.0:
            continue
        c1 = ctot - c0
        if c1 <= 0.0:
            continue
        s0 = float(pref_v[s])
        s1 = s_tot - s0
        m0 = s0 / c0
        m1 = s1 / c1
        p0 = c0 / ctot
        p1 = c1 / ctot
        d = m0 - m1
        eta = p0 * p1 * d * d / var
        if not math.isfinite(eta):
            continue
        if best is None or eta > best:
            best = eta
    return best


def hist_stats(counts, x):
    c = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(c))
    npos = int(np.count_nonzero(c > 0.0))
    if total <= 0.0 or npos < 2:
        return total, npos, 0.0
    mean = float(np.sum(c * x)) / total
    d = x - mean
    var = float(np.sum(c * d * d)) / total
    return total, npos, var


def solve(data):
    edges, tiles, cutoff, lo, hi = validate(data)

    x = 0.5 * (np.asarray(edges[:-1], dtype=np.float64) +
               np.asarray(edges[1:], dtype=np.float64))
    cand = candidate_splits(edges, lo, hi)

    tile_bmaxes = []
    selected = []
    for idx, t in enumerate(tiles):
        if 2 * t["valid_pixels"] < t["tile_pixels"]:
            tile_bmaxes.append(None)
            continue
        total, npos, var = hist_stats(t["counts"], x)
        bm = tile_bmax(t["counts"], x, cand, total, npos, var)
        tile_bmaxes.append(None if bm is None else float(bm))
        if bm is not None and bm > cutoff:
            selected.append(idx)

    base = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmaxes,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    if not selected:
        return base

    nbins = len(edges) - 1
    pooled = [0.0] * nbins
    for idx in selected:
        cnts = tiles[idx]["counts"]
        for i in range(nbins):
            pooled[i] += cnts[i]

    ptotal, pnpos, pvar = hist_stats(pooled, x)
    if ptotal <= 0.0 or pnpos < 2 or not math.isfinite(pvar) or pvar <= 0.0:
        return base

    c = np.asarray(pooled, dtype=np.float64)
    v = c * x
    pref_c = np.cumsum(c)
    pref_v = np.cumsum(v)
    s_tot = float(pref_v[-1])

    etas = []
    for s in cand:
        c0 = float(pref_c[s])
        if c0 <= 0.0:
            etas.append((s, None))
            continue
        c1 = ptotal - c0
        if c1 <= 0.0:
            etas.append((s, None))
            continue
        s0 = float(pref_v[s])
        s1 = s_tot - s0
        m0 = s0 / c0
        m1 = s1 / c1
        p0 = c0 / ptotal
        p1 = c1 / ptotal
        d = m0 - m1
        eta = p0 * p1 * d * d / pvar
        if not math.isfinite(eta):
            etas.append((s, None))
        else:
            etas.append((s, float(eta)))

    defined = [(s, e) for s, e in etas if e is not None]
    if not defined:
        return base

    eta_max = max(e for _, e in defined)
    chosen_s, chosen_eta = None, None
    for s, e in etas:
        if e is None:
            continue
        if e >= eta_max - 1e-12:
            chosen_s, chosen_eta = s, e
            break
    if chosen_s is None:
        chosen_s, chosen_eta = defined[0]

    return {
        "status": "OK",
        "tile_bmax": tile_bmaxes,
        "selected_tiles": [int(i) for i in selected],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(chosen_eta),
    }


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        result = invalid_result()
    else:
        try:
            result = solve(data)
        except InvalidInput:
            result = invalid_result()
        except Exception:
            result = invalid_result()

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
