import json
import math
from pathlib import Path


def is_valid_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_valid_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required_keys = {"bin_edges", "tiles", "bmax_cutoff", "threshold_range"}
    if not required_keys.issubset(data.keys()):
        return False

    bin_edges = data["bin_edges"]
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    for e in bin_edges:
        if not is_valid_number(e):
            return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_valid_number(bmax_cutoff) or not (0 < bmax_cutoff < 1):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range[0], threshold_range[1]
    if not (is_valid_number(lo) and is_valid_number(hi)) or lo > hi:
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
        for c in counts:
            if not is_valid_number(c) or c < 0:
                return False

        if not (is_valid_int(valid_pixels) and is_valid_int(tile_pixels)):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_eta_candidates(counts, centers, candidate_splits):
    B = len(counts)
    if B < 2 or not candidate_splits:
        return None

    pos_bins = sum(1 for c in counts if c > 0)
    total_count = float(sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return None

    weighted_sum = sum(c * x for c, x in zip(counts, centers))
    mean_total = weighted_sum / total_count
    sigma_t2 = sum(c * ((x - mean_total) ** 2) for c, x in zip(counts, centers)) / total_count
    if sigma_t2 <= 0.0:
        return None

    prefix_count = [0.0] * B
    prefix_weighted = [0.0] * B
    running_c = 0.0
    running_w = 0.0
    for i in range(B):
        running_c += float(counts[i])
        running_w += float(counts[i]) * centers[i]
        prefix_count[i] = running_c
        prefix_weighted[i] = running_w

    etas = {}
    for s in candidate_splits:
        c0 = prefix_count[s]
        c1 = total_count - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        p0 = c0 / total_count
        p1 = c1 / total_count
        m0 = prefix_weighted[s] / c0
        m1 = (weighted_sum - prefix_weighted[s]) / c1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t2
        etas[s] = float(eta)

    if not etas:
        return None
    return etas


def write_result(result):
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result({
            "status": "INVALID_INPUT",
            "tile_bmax": None,
            "selected_tiles": None,
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })
        return

    if not validate_input(data):
        write_result({
            "status": "INVALID_INPUT",
            "tile_bmax": None,
            "selected_tiles": None,
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    B = len(bin_edges) - 1
    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    lo, hi = float(data["threshold_range"][0]), float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])
    tiles = data["tiles"]

    candidate_splits = [
        s for s in range(B - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = [float(c) for c in tile["counts"]]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_eta_candidates(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = max(etas.values())
        tile_bmax.append(float(bmax))
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))

    if not selected_tiles:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })
        return

    pooled_counts = [0.0] * B
    for idx in selected_tiles:
        t_counts = tiles[idx]["counts"]
        for i in range(B):
            pooled_counts[i] += float(t_counts[i])

    pooled_etas = compute_eta_candidates(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })
        return

    eta_max = max(pooled_etas.values())
    chosen_s = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    threshold = float(bin_edges[chosen_s + 1])
    criterion = float(pooled_etas[chosen_s])

    write_result({
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": chosen_s,
        "threshold": threshold,
        "criterion": criterion,
    })


if __name__ == "__main__":
    main()
