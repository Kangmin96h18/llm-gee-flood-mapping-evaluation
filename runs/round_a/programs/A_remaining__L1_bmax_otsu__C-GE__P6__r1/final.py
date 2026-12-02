import json
import math
from pathlib import Path


def is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_int_value(val):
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
    required_keys = {"bin_edges", "tiles", "bmax_cutoff", "threshold_range"}
    if not required_keys.issubset(data.keys()):
        return False

    bin_edges = data["bin_edges"]
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_finite_number(x) for x in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    b_count = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_finite_number(bmax_cutoff) or not (0.0 < float(bmax_cutoff) < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not (is_finite_number(lo) and is_finite_number(hi)) or not (float(lo) <= float(hi)):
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

        if not isinstance(counts, list) or len(counts) != b_count:
            return False
        if not all(is_finite_number(c) and float(c) >= 0.0 for c in counts):
            return False
        if not (is_int_value(valid_pixels) and is_int_value(tile_pixels)):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_etas(counts, centers, candidate_indices):
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = sum(counts)
    if total <= 0.0 or pos_bins < 2 or not candidate_indices:
        return {}

    mean_total = sum(c * x for c, x in zip(counts, centers)) / total
    var_total = sum(c * ((x - mean_total) ** 2) for c, x in zip(counts, centers)) / total
    if var_total <= 0.0:
        return {}

    cand_set = set(candidate_indices)
    etas = {}
    n0 = 0.0
    wx0 = 0.0
    total_wx = sum(c * x for c, x in zip(counts, centers))

    for s in range(len(counts) - 1):
        c = counts[s]
        n0 += c
        wx0 += c * centers[s]
        if s in cand_set:
            n1 = total - n0
            if n0 > 0.0 and n1 > 0.0:
                p0 = n0 / total
                p1 = n1 / total
                m0 = wx0 / n0
                m1 = (total_wx - wx0) / n1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
                etas[s] = float(eta)

    return etas


def solve(data):
    if not validate_input(data):
        return invalid_output()

    bin_edges = [float(x) for x in data["bin_edges"]]
    b_count = len(bin_edges) - 1
    centers = [0.5 * (bin_edges[i] + bin_edges[i + 1]) for i in range(b_count)]
    lo, hi = float(data["threshold_range"][0]), float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_indices = [
        s for s in range(b_count - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(data["tiles"]):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = [float(c) for c in tile["counts"]]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, centers, candidate_indices)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled_counts = [0.0] * b_count
    for idx in selected_tiles:
        for i, c in enumerate(data["tiles"][idx]["counts"]):
            pooled_counts[i] += float(c)

    pooled_etas = compute_etas(pooled_counts, centers, candidate_indices)
    eta_max = max(pooled_etas.values())
    chosen_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(chosen_s),
        "threshold": float(bin_edges[chosen_s + 1]),
        "criterion": float(pooled_etas[chosen_s]),
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        result = solve(data)
    except Exception:
        result = invalid_output()

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
