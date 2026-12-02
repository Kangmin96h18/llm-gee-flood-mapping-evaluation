import json
import math
import numpy as np


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def no_tile_result(tile_bmax):
    return {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float) and math.isfinite(v) and float(v).is_integer():
        return int(v)
    return None


def eta_matrix(C, x, cand):
    """Return (eta, good) for a 2-D array of per-tile histograms (N, B).

    eta has shape (N, B-1); undefined entries are -inf.
    """
    N, B = C.shape
    if B < 2:
        return None, None
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        T = C.sum(axis=1)
        npos = (C > 0).sum(axis=1)
        ok = (T > 0) & (npos >= 2)
        Tsf = np.where(T > 0, T, 1.0)
        CX = C * x
        tot = CX.sum(axis=1)
        mean = tot / Tsf
        var = (C * (x[None, :] - mean[:, None]) ** 2).sum(axis=1) / Tsf
        cs = np.cumsum(C, axis=1)[:, : B - 1]
        cxs = np.cumsum(CX, axis=1)[:, : B - 1]
        S0 = cs
        M0 = cxs
        S1 = T[:, None] - S0
        M1 = tot[:, None] - M0
        good = ok[:, None] & (var[:, None] > 0) & cand[None, :] & (S0 > 0) & (S1 > 0)
        S0s = np.where(S0 > 0, S0, 1.0)
        S1s = np.where(S1 > 0, S1, 1.0)
        vs = np.where(var[:, None] > 0, var[:, None], 1.0)
        num = (S0 * S1) / (Tsf[:, None] ** 2) * ((M0 / S0s - M1 / S1s) ** 2)
        eta = np.where(good, num / vs, -np.inf)
    return eta, good


def compute(data):
    if not isinstance(data, dict):
        return invalid_result()

    edges_raw = data.get("bin_edges")
    tiles_raw = data.get("tiles")
    cutoff_raw = data.get("bmax_cutoff")
    tr = data.get("threshold_range")

    if not isinstance(edges_raw, list) or len(edges_raw) < 2:
        return invalid_result()
    if not isinstance(tiles_raw, list) or len(tiles_raw) == 0:
        return invalid_result()
    if not is_number(cutoff_raw):
        return invalid_result()
    cutoff = float(cutoff_raw)
    if not (0.0 < cutoff < 1.0):
        return invalid_result()
    if not isinstance(tr, (list, tuple)) or len(tr) != 2:
        return invalid_result()
    if not (is_number(tr[0]) and is_number(tr[1])):
        return invalid_result()
    lo = float(tr[0])
    hi = float(tr[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        return invalid_result()

    edges = []
    for e in edges_raw:
        if not is_number(e):
            return invalid_result()
        ef = float(e)
        if not math.isfinite(ef):
            return invalid_result()
        edges.append(ef)
    B = len(edges) - 1
    for i in range(1, len(edges)):
        if not (edges[i] > edges[i - 1]):
            return invalid_result()

    n = len(tiles_raw)
    counts = np.zeros((n, B), dtype=np.float64)
    eligible = np.zeros(n, dtype=bool)
    for i, t in enumerate(tiles_raw):
        if not isinstance(t, dict):
            return invalid_result()
        c = t.get("counts")
        vp = as_int(t.get("valid_pixels"))
        tp = as_int(t.get("tile_pixels"))
        if not isinstance(c, list) or len(c) != B:
            return invalid_result()
        if vp is None or tp is None:
            return invalid_result()
        if tp <= 0 or vp < 0 or vp > tp:
            return invalid_result()
        row = np.empty(B, dtype=np.float64)
        for k, v in enumerate(c):
            if not is_number(v):
                return invalid_result()
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                return invalid_result()
            row[k] = fv
        counts[i, :] = row
        eligible[i] = (2 * vp >= tp)

    edges_arr = np.asarray(edges, dtype=np.float64)
    x = (edges_arr[:-1] + edges_arr[1:]) / 2.0
    cand = (edges_arr[1:B] >= lo) & (edges_arr[1:B] <= hi)  # index s -> edges[s+1]

    tile_bmax = [None] * n
    if B >= 2:
        chunk = max(1, int(2000000 // max(B, 1)))
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            C = counts[start:end]
            eta, good = eta_matrix(C, x, cand)
            if eta is None:
                continue
            anygood = good.any(axis=1)
            bm = eta.max(axis=1)
            for j in range(end - start):
                if anygood[j]:
                    tile_bmax[start + j] = float(bm[j])

    selected = []
    for i in range(n):
        if eligible[i]:
            b = tile_bmax[i]
            if b is not None and b > cutoff:
                selected.append(i)

    if not selected:
        return no_tile_result(tile_bmax)

    pooled = counts[selected, :].sum(axis=0)
    if B < 2:
        return no_tile_result(tile_bmax)

    eta, good = eta_matrix(pooled.reshape(1, B), x, cand)
    row_eta = eta[0]
    defined = np.where(good[0])[0]
    if defined.size == 0:
        return no_tile_result(tile_bmax)

    eta_max = float(row_eta[defined].max())
    best = None
    for s in defined:
        if float(row_eta[s]) >= eta_max - 1e-12:
            best = int(s)
            break
    if best is None:
        best = int(defined[int(np.argmax(row_eta[defined]))])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": int(best),
        "threshold": float(edges[best + 1]),
        "criterion": float(row_eta[best]),
    }


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        result = invalid_result()
    else:
        try:
            result = compute(data)
        except Exception:
            result = invalid_result()

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
