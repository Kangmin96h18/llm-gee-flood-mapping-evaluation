import json
import math
from pathlib import Path
import numpy as np


def is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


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
    required = {"bin_edges", "tiles", "bmax_cutoff", "threshold_range"}
    if not required.issubset(data.keys()):
        return False

    bin_edges = data["bin_edges"]
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_finite_number(x) for x in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    b = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_finite_number(bmax_cutoff) or not (0.0 < bmax_cutoff < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    if not all(is_finite_number(x) for x in threshold_range):
        return False
    if not (threshold_range[0] <= threshold_range[1]):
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
        if not isinstance(counts, list) or len(counts) != b:
            return False
        if not all(is_finite_number(c) and c >= 0.0 for c in counts):
            return False
        vp = tile["valid_pixels"]
        tp = tile["tile_pixels"]
        if not (is_int(vp) and is_int(tp)):
            return False
        if tp <= 0 or vp < 0 or vp > tp:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    counts_arr = np.asarray(counts, dtype=np.float64)
    pos_bins = int(np.sum(counts_arr > 0.0))
    total = float(np.sum(counts_arr))
    if total <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    mean_total = float(np.sum(counts_arr * centers) / total)
    var_total = float(np.sum(counts_arr * (centers - mean_total) ** 2) / total)
    if var_total <= 0.0:
        return {}

    cum_counts = np.cumsum(counts_arr)
    cum_weighted = np.cumsum(counts_arr * centers)
    total_weighted = cum_weighted[-1]

    etas = {}
    for s in candidate_splits:
        n0 = float(cum_counts[s])
        n1 = float(total - n0)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = float(cum_weighted[s]) / n0
        m1 = float(total_weighted - cum_weighted[s]) / n1
        eta = (p0 * p1 * (m0 - m1) ** 2) / var_total
        etas[s] = float(eta)
    return etas


def solve():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        Path("result.json").write_text(
            json.dumps(invalid_output(), allow_nan=False), encoding="utf-8"
        )
        return

    if not validate_input(data):
        Path("result.json").write_text(
            json.dumps(invalid_output(), allow_nan=False), encoding="utf-8"
        )
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    b = len(bin_edges) - 1
    edges_arr = np.asarray(bin_edges, dtype=np.float64)
    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    lo, hi = float(data["threshold_range"][0]), float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_splits = [
        s for s in range(b - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = np.zeros(b, dtype=np.float64)

    for idx, tile in enumerate(data["tiles"]):
        vp = int(tile["valid_pixels"])
        tp = int(tile["tile_pixels"])
        counts = [float(c) for c in tile["counts"]]
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)
        if bmax_val > bmax_cutoff:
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
        pooled_etas = compute_etas(pooled_counts, centers, candidate_splits)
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

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    solve()
