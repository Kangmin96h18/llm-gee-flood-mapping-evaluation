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


def is_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        try:
            return math.isfinite(float(v))
        except (OverflowError, ValueError):
            return False
    return False


def to_int(v):
    if isinstance(v, bool):
        raise ValueError
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    raise ValueError


def parse_input(data):
    if not isinstance(data, dict):
        return None

    edges_raw = data.get("bin_edges")
    if not isinstance(edges_raw, list) or len(edges_raw) < 2:
        return None

    for i in range(len(edges_raw) - 1):
        if not is_number(edges_raw[i]) or not is_number(edges_raw[i + 1]):
            return None
        if not (edges_raw[i] < edges_raw[i + 1]):
            return None

    edges = [float(v) for v in edges_raw]
    B = len(edges) - 1

    cutoff_raw = data.get("bmax_cutoff")
    if not is_number(cutoff_raw):
        return None
    cutoff = float(cutoff_raw)
    if not (0.0 < cutoff < 1.0):
        return None

    tr = data.get("threshold_range")
    if not isinstance(tr, list) or len(tr) != 2:
        return None
    if not is_number(tr[0]) or not is_number(tr[1]):
        return None
    lo = float(tr[0])
    hi = float(tr[1])
    if lo > hi:
        return None

    tiles_raw = data.get("tiles")
    if not isinstance(tiles_raw, list) or len(tiles_raw) == 0:
        return None

    counts = []
    valid_pixels = []
    tile_pixels = []

    for tile in tiles_raw:
        if not isinstance(tile, dict):
            return None

        raw_counts = tile.get("counts")
        if not isinstance(raw_counts, list) or len(raw_counts) != B:
            return None

        row = []
        for v in raw_counts:
            if not is_number(v):
                return None
            f = float(v)
            if f < 0.0:
                return None
            row.append(f)
        counts.append(row)

        try:
            vp = to_int(tile["valid_pixels"])
            tp = to_int(tile["tile_pixels"])
        except Exception:
            return None

        if vp < 0 or tp <= 0 or vp > tp:
            return None

        valid_pixels.append(vp)
        tile_pixels.append(tp)

    return edges, counts, valid_pixels, tile_pixels, cutoff, lo, hi


def candidate_etas(c, y, cand):
    c = np.asarray(c, dtype=np.float64)

    if cand.size == 0:
        return None

    T = float(np.sum(c))
    if not math.isfinite(T) or T <= 0.0:
        return None

    positive_bins = int(np.count_nonzero(c > 0.0))
    if positive_bins < 2:
        return None

    cy = c * y
    total_cy = float(np.sum(cy))
    mean_y = total_cy / T

    var = float(np.sum(c * ((y - mean_y) ** 2)) / T)

    if (not math.isfinite(var)) or var <= 0.0:
        c_ld = c.astype(np.longdouble)
        y_ld = y.astype(np.longdouble)
        T_ld = c_ld.sum()
        if T_ld <= 0:
            return None
        mean_ld = (c_ld * y_ld).sum() / T_ld
        var_ld = (c_ld * ((y_ld - mean_ld) ** 2)).sum() / T_ld
        var = float(var_ld)

    if (not math.isfinite(var)) or var <= 0.0:
        return None

    pref_c = np.cumsum(c)
    pref_cy = np.cumsum(cy)

    s = cand
    c0 = pref_c[s]
    c1 = T - c0
    valid = (c0 > 0.0) & (c1 > 0.0)

    if not np.any(valid):
        return None

    s_ok = s[valid]
    c0_ok = pref_c[s_ok]
    c1_ok = T - c0_ok
    sum0 = pref_cy[s_ok]

    m0 = sum0 / c0_ok
    m1 = (total_cy - sum0) / c1_ok

    eta = (c0_ok / T) * (c1_ok / T) * ((m0 - m1) ** 2) / var

    finite = np.isfinite(eta)
    if not np.all(finite):
        s_ok = s_ok[finite]
        eta = eta[finite]
        if eta.size == 0:
            return None

    return s_ok, eta


def solve(edges, counts, valid_pixels, tile_pixels, cutoff, lo, hi):
    edge_arr = np.asarray(edges, dtype=np.float64)
    B = len(edges) - 1

    x = (edge_arr[:-1] + edge_arr[1:]) / 2.0
    y = x - x[0]

    candidate_mask = (edge_arr[1:B] >= lo) & (edge_arr[1:B] <= hi)
    cand = np.nonzero(candidate_mask)[0]

    n_tiles = len(counts)
    tile_bmax = [None] * n_tiles
    selected = []

    for i in range(n_tiles):
        if 2 * valid_pixels[i] >= tile_pixels[i]:
            res = candidate_etas(counts[i], y, cand)
            if res is not None:
                s_ok, eta = res
                if eta.size > 0:
                    bmax = float(np.max(eta))
                    if math.isfinite(bmax):
                        tile_bmax[i] = bmax
                        if bmax > cutoff:
                            selected.append(i)

    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = np.zeros(B, dtype=np.float64)
    for i in selected:
        pooled += np.asarray(counts[i], dtype=np.float64)

    res = candidate_etas(pooled, y, cand)

    if res is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    s_ok, eta = res

    imax = int(np.argmax(eta))
    eta_max = float(eta[imax])
    target = eta_max - 1e-12

    within = np.flatnonzero(eta >= target)
    if within.size > 0:
        j = int(within[0])
    else:
        j = imax

    split_index = int(s_ok[j])
    criterion = float(eta[j])
    threshold = float(edge_arr[split_index + 1])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        result = invalid_result()
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
        return

    parsed = parse_input(data)
    if parsed is None:
        result = invalid_result()
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
        return

    try:
        result = solve(*parsed)
    except Exception:
        result = invalid_result()

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
