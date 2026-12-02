import json
import math
import numpy as np


INVALID_RESULT = {
    "status": "INVALID_INPUT",
    "tile_bmax": None,
    "selected_tiles": None,
    "split_index": None,
    "threshold": None,
    "criterion": None,
}


def is_number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except Exception:
        return False


def parse_input(obj):
    if not isinstance(obj, dict):
        return None

    try:
        edges_in = obj["bin_edges"]
        tiles_in = obj["tiles"]
        cutoff_in = obj["bmax_cutoff"]
        threshold_range = obj["threshold_range"]
    except Exception:
        return None

    if not isinstance(edges_in, list) or len(edges_in) < 2:
        return None

    edges = []
    for e in edges_in:
        if not is_number(e):
            return None
        edges.append(float(e))

    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            return None

    B = len(edges) - 1

    if not isinstance(tiles_in, list) or len(tiles_in) == 0:
        return None

    if not is_number(cutoff_in):
        return None
    cutoff = float(cutoff_in)
    if not (0.0 < cutoff < 1.0):
        return None

    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return None
    if not is_number(threshold_range[0]) or not is_number(threshold_range[1]):
        return None

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    if not (lo <= hi):
        return None

    tiles = []
    for tile in tiles_in:
        if not isinstance(tile, dict):
            return None
        if "counts" not in tile or "valid_pixels" not in tile or "tile_pixels" not in tile:
            return None

        counts_in = tile["counts"]
        if not isinstance(counts_in, list) or len(counts_in) != B:
            return None

        counts = []
        for v in counts_in:
            if not is_number(v):
                return None
            fv = float(v)
            if fv < 0.0:
                return None
            counts.append(fv)

        valid_pixels = tile["valid_pixels"]
        tile_pixels = tile["tile_pixels"]

        if isinstance(valid_pixels, bool) or not isinstance(valid_pixels, int):
            return None
        if isinstance(tile_pixels, bool) or not isinstance(tile_pixels, int):
            return None

        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return None

        tiles.append({
            "counts": counts,
            "valid_pixels": valid_pixels,
            "tile_pixels": tile_pixels,
        })

    return edges, B, tiles, cutoff, lo, hi


def histogram_stats(counts, centers):
    c = np.asarray(counts, dtype=np.float64)
    x = np.asarray(centers, dtype=np.float64)

    total = float(np.sum(c))
    if total == 0.0:
        return None

    if int(np.count_nonzero(c > 0.0)) < 2:
        return None

    weighted_sum = float(np.dot(c, x))
    mean = weighted_sum / total
    variance = float(np.dot(c, (x - mean) ** 2) / total)

    if not (variance > 0.0):
        cl = c.astype(np.longdouble)
        xl = x.astype(np.longdouble)
        total_l = cl.sum()
        weighted_sum_l = (cl * xl).sum()
        mean_l = weighted_sum_l / total_l
        variance_l = (cl * (xl - mean_l) ** 2).sum() / total_l
        variance = float(variance_l)
        if not (variance > 0.0):
            return None

    prefix_c = np.cumsum(c)
    prefix_w = np.cumsum(c * x)

    B = c.size
    suffix_c = np.zeros(B + 1, dtype=np.float64)
    suffix_w = np.zeros(B + 1, dtype=np.float64)

    for i in range(B - 1, -1, -1):
        suffix_c[i] = suffix_c[i + 1] + c[i]
        suffix_w[i] = suffix_w[i + 1] + c[i] * x[i]

    return total, variance, prefix_c, prefix_w, suffix_c, suffix_w


def split_etas(stats, allowed_splits):
    total, variance, prefix_c, prefix_w, suffix_c, suffix_w = stats

    results = []
    for s in allowed_splits:
        c0 = float(prefix_c[s])
        c1 = float(suffix_c[s + 1])

        if c0 <= 0.0 or c1 <= 0.0:
            continue

        s0 = float(prefix_w[s])
        s1 = float(suffix_w[s + 1])

        m0 = s0 / c0
        m1 = s1 / c1

        eta = (c0 / total) * (c1 / total) * ((m0 - m1) ** 2) / variance

        if not math.isfinite(eta):
            continue

        results.append((s, float(eta)))

    return results


def write_result(result):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result(INVALID_RESULT)
        return

    parsed = parse_input(data)
    if parsed is None:
        write_result(INVALID_RESULT)
        return

    edges, B, tiles, cutoff, lo, hi = parsed

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    allowed_splits = [
        s for s in range(B - 1)
        if lo <= edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue

        stats = histogram_stats(tile["counts"], centers)
        if stats is None:
            tile_bmax.append(None)
            continue

        etas = split_etas(stats, allowed_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(e for _, e in etas))
        tile_bmax.append(bmax)

        if bmax > cutoff:
            selected_tiles.append(idx)

    if not selected_tiles:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
        write_result(result)
        return

    pooled = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled += np.asarray(tiles[idx]["counts"], dtype=np.float64)

    stats = histogram_stats(pooled, centers)
    chosen = None

    if stats is not None:
        etas = split_etas(stats, allowed_splits)
        if etas:
            eta_max = float(max(e for _, e in etas))
            for s, eta in etas:
                if eta >= eta_max - 1e-12:
                    chosen = (s, eta)
                    break

    if chosen is None:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    else:
        split_index, criterion = chosen
        result = {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": [int(i) for i in selected_tiles],
            "split_index": int(split_index),
            "threshold": float(edges[split_index + 1]),
            "criterion": float(criterion),
        }

    write_result(result)


if __name__ == "__main__":
    main()
