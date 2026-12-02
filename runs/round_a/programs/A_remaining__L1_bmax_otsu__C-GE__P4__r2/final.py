import json
import math
import numpy as np


def is_valid_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_valid_int(x):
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
    if not all(is_valid_number(e) for e in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_valid_number(bmax_cutoff) or not (0.0 < bmax_cutoff < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not (is_valid_number(lo) and is_valid_number(hi)) or not (lo <= hi):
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
        vp = tile["valid_pixels"]
        tp = tile["tile_pixels"]
        if not isinstance(counts, list) or len(counts) != B:
            return False
        if not all(is_valid_number(c) and c >= 0.0 for c in counts):
            return False
        if not (is_valid_int(vp) and is_valid_int(tp)):
            return False
        if not (tp > 0 and 0 <= vp <= tp):
            return False

    return True


def compute_candidates_eta(counts, bin_edges, centers, candidate_splits):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float( np.sum(counts) )
    if total <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    weights = counts / total
    mu_t = float(np.sum(weights * centers))
    sigma_t_sq = float(np.sum(weights * ((centers - mu_t) ** 2)))
    if sigma_t_sq <= 0.0:
        return {}

    cum_counts = np.cumsum(counts, dtype=np.float64)
    cum_wx = np.cumsum(counts * centers, dtype=np.float64)
    total_wx = cum_wx[-1]

    etas = {}
    for s in candidate_splits:
        n0 = float(cum_counts[s])
        n1 = float(total - n0)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = float(cum_wx[s]) / n0
        m1 = float(total_wx - cum_wx[s]) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq
        if math.isfinite(eta):
            etas[s] = float(eta)

    return etas


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_output(), f)
        return

    if not validate_input(data):
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_output(), f)
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    B = len(bin_edges) - 1
    edges_arr = np.array(bin_edges, dtype=np.float64)
    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    lo = float(data["threshold_range"][0])
    hi = float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_splits = [
        s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = np.zeros(B, dtype=np.float64)

    for idx, tile in enumerate(data["tiles"]):
        vp = int(tile["valid_pixels"])
        tp = int(tile["tile_pixels"])
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        counts = np.array([float(c) for c in tile["counts"]], dtype=np.float64)
        etas = compute_candidates_eta(counts, bin_edges, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))
            pooled_counts += counts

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
        pooled_etas = compute_candidates_eta(
            pooled_counts, bin_edges, centers, candidate_splits
        )
        eta_max = max(pooled_etas.values())
        chosen_s = min(
            s for s, val in pooled_etas.items() if val >= eta_max - 1e-12
        )
        result = {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": int(chosen_s),
            "threshold": float(bin_edges[chosen_s + 1]),
            "criterion": float(pooled_etas[chosen_s]),
        }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
