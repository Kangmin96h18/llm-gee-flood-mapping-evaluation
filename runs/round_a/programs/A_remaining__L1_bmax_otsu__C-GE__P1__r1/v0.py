import json
import math
import numpy as np


def write_result(
    status,
    tile_bmax=None,
    selected_tiles=None,
    split_index=None,
    threshold=None,
    criterion=None,
):
    out = {
        "status": status,
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False, indent=2)


def is_valid_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def is_valid_int(x):
    return not isinstance(x, bool) and isinstance(x, int)


def validate_input(data):
    if not isinstance(data, dict):
        return False
    for key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if key not in data:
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
    if not (is_valid_number(lo) and is_valid_number(hi)) or lo > hi:
        return False

    tiles = data["tiles"]
    if not isinstance(tiles, list) or len(tiles) == 0:
        return False

    for t in tiles:
        if not isinstance(t, dict):
            return False
        for k in ("counts", "valid_pixels", "tile_pixels"):
            if k not in t:
                return False
        counts = t["counts"]
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if not isinstance(counts, list) or len(counts) != B:
            return False
        if not all(is_valid_number(c) and c >= 0.0 for c in counts):
            return False
        if not (is_valid_int(vp) and is_valid_int(tp)):
            return False
        if tp <= 0 or vp < 0 or vp > tp:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    if B < 2 or not candidate_splits:
        return {}

    pos_bins = sum(1 for c in counts if c > 0.0)
    total_count = float(np.sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return {}

    p = counts / total_count
    mu_T = float(np.sum(p * centers))
    sigma_T2 = float(np.sum(p * (centers - mu_T) ** 2))
    if sigma_T2 <= 0.0 or not math.isfinite(sigma_T2):
        return {}

    # Compute prefix sums for class 0 and suffix sums for class 1 to avoid cancellation
    cum_c0 = np.cumsum(counts)
    cum_wx0 = np.cumsum(counts * centers)

    rev_c1 = np.cumsum(counts[::-1])[::-1]
    rev_wx1 = np.cumsum((counts * centers)[::-1])[::-1]

    etas = {}
    for s in candidate_splits:
        c0 = float(cum_c0[s])
        c1 = float(rev_c1[s + 1])
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        P0 = c0 / total_count
        P1 = c1 / total_count
        m0 = float(cum_wx0[s]) / c0
        m1 = float(rev_wx1[s + 1]) / c1
        eta = (P0 * P1 * ((m0 - m1) ** 2)) / sigma_T2
        if math.isfinite(eta):
            etas[s] = float(eta)

    return etas


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not validate_input(data):
        write_result("INVALID_INPUT")
        return

    bin_edges = [float(e) for e in data["bin_edges"]]
    B = len(bin_edges) - 1
    edges_arr = np.array(bin_edges, dtype=np.float64)
    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    lo, hi = float(data["threshold_range"][0]), float(
        data["threshold_range"][1]
    )
    bmax_cutoff = float(data["bmax_cutoff"])

    # Candidate splits s = 0 ... B-2 where lo <= bin_edges[s+1] <= hi
    candidate_splits = [s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi]

    tile_bmax = []
    selected_tiles = []
    tiles = data["tiles"]

    for idx, t in enumerate(tiles):
        vp = int(t["valid_pixels"])
        tp = int(t["tile_pixels"])
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        counts = np.array([float(c) for c in t["counts"]], dtype=np.float64)
        etas = compute_etas(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
        else:
            bmax_val = float(max(etas.values()))
            tile_bmax.append(bmax_val)
            if bmax_val > bmax_cutoff:
                selected_tiles.append(int(idx))

    if not selected_tiles:
        write_result(
            status="NO_BIMODAL_TILE",
            tile_bmax=tile_bmax,
            selected_tiles=[],
            split_index=None,
            threshold=None,
            criterion=None,
        )
        return

    pooled_counts = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled_counts += np.array(
            [float(c) for c in tiles[idx]["counts"]], dtype=np.float64
        )

    pooled_etas = compute_etas(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        write_result(
            status="NO_BIMODAL_TILE",
            tile_bmax=tile_bmax,
            selected_tiles=[],
            split_index=None,
            threshold=None,
            criterion=None,
        )
        return

    eta_max = max(pooled_etas.values())
    chosen_s = min(
        s for s, val in pooled_etas.items() if val >= eta_max - 1e-12
    )
    chosen_threshold = float(bin_edges[chosen_s + 1])
    chosen_criterion = float(pooled_etas[chosen_s])

    write_result(
        status="OK",
        tile_bmax=tile_bmax,
        selected_tiles=selected_tiles,
        split_index=int(chosen_s),
        threshold=chosen_threshold,
        criterion=chosen_criterion,
    )


if __name__ == "__main__":
    main()
