import json
import math
from pathlib import Path
import numpy as np


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def invalid_output():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required_keys = {"bin_edges", "tiles", "bmax_cutoff", "threshold_range"}
    if not required_keys.issubset(data.keys()):
        return False

    bin_edges = data["bin_edges"]
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_num(x) for x in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_num(bmax_cutoff) or not (0.0 < bmax_cutoff < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not (is_num(lo) and is_num(hi)) or not (lo <= hi):
        return False

    tiles = data["tiles"]
    if not isinstance(tiles, list) or len(tiles) == 0:
        return False

    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        if not {"counts", "valid_pixels", "tile_pixels"}.issubset(tile.keys()):
            return False
        counts = tile["counts"]
        valid_pixels = tile["valid_pixels"]
        tile_pixels = tile["tile_pixels"]
        if not isinstance(counts, list) or len(counts) != B:
            return False
        if not all(is_num(c) and c >= 0.0 for c in counts):
            return False
        if not (is_int(valid_pixels) and is_int(tile_pixels)):
            return False
        if not (tile_pixels > 0 and 0 <= valid_pixels <= tile_pixels):
            return False

    return True


def compute_etas(counts, bin_centres, candidate_splits):
    counts_arr = np.asarray(counts, dtype=np.float64)
    pos_bins = int(np.sum(counts_arr > 0.0))
    total = float(np.sum(counts_arr))
    if total <= 0.0 or pos_bins < 2:
        return {}

    mean_total = float(np.sum(counts_arr * bin_centres) / total)
    var_total = float(np.sum(counts_arr * (bin_centres - mean_total) ** 2) / total)
    if var_total <= 0.0:
        return {}

    cum_counts = np.cumsum(counts_arr)
    cum_weighted = np.cumsum(counts_arr * bin_centres)
    total_weighted = cum_weighted[-1]

    etas = {}
    for s in candidate_splits:
        n0 = float(cum_counts[s])
        n1 = float(total - n0)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = float(cum_weighted[s] / n0)
        m1 = float((total_weighted - cum_weighted[s]) / n1)
        eta = (p0 * p1 * (m0 - m1) ** 2) / var_total
        etas[s] = float(eta)
    return etas


def solve():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        out = invalid_output()
        Path("result.json").write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
        return

    if not validate_input(data):
        out = invalid_output()
        Path("result.json").write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    B = len(bin_edges) - 1
    edges_arr = np.asarray(bin_edges, dtype=np.float64)
    bin_centres = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    lo, hi = float(data["threshold_range"][0]), float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_splits = [
        s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = np.zeros(B, dtype=np.float64)

    for idx, tile in enumerate(data["tiles"]):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = [float(c) for c in tile["counts"]]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, bin_centres, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))
            pooled_counts += np.asarray(counts, dtype=np.float64)

    if not selected_tiles:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    else:
        pooled_etas = compute_etas(pooled_counts, bin_centres, candidate_splits)
        eta_max = max(pooled_etas.values())
        chosen_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
        result = {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": int(chosen_s),
            "threshold": float(bin_edges[chosen_s + 1]),
            "criterion": float(pooled_etas[chosen_s]),
        }

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    solve()
