import json
import math
from pathlib import Path


def is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_valid_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def invalid_input_result():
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
    for x in bin_edges:
        if not is_finite_number(x):
            return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_finite_number(bmax_cutoff) or not (0.0 < float(bmax_cutoff) < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range[0], threshold_range[1]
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

        if not isinstance(counts, list) or len(counts) != B:
            return False
        for c in counts:
            if not is_finite_number(c) or float(c) < 0.0:
                return False

        if not (is_valid_int(valid_pixels) and is_valid_int(tile_pixels)):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_etas(counts, bin_centres, candidate_splits):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total_count = math.fsum(counts)
    if total_count <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    total_moment = math.fsum(c * x for c, x in zip(counts, bin_centres))
    m_t = total_moment / total_count
    sigma_t_sq = math.fsum(c * ((x - m_t) ** 2) for c, x in zip(counts, bin_centres)) / total_count
    if sigma_t_sq <= 0.0:
        return {}

    etas = {}
    for s in candidate_splits:
        n0 = math.fsum(counts[: s + 1])
        n1 = math.fsum(counts[s + 1 :])
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total_count
        p1 = n1 / total_count
        m0 = math.fsum(counts[i] * bin_centres[i] for i in range(s + 1)) / n0
        m1 = math.fsum(counts[i] * bin_centres[i] for i in range(s + 1, B)) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq
        etas[s] = float(eta)

    return etas


def solve():
    input_path = Path("input.json")
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception:
        Path("result.json").write_text(
            json.dumps(invalid_input_result(), allow_nan=False), encoding="utf-8"
        )
        return

    if not validate_input(data):
        Path("result.json").write_text(
            json.dumps(invalid_input_result(), allow_nan=False), encoding="utf-8"
        )
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    B = len(bin_edges) - 1
    bin_centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    lo = float(data["threshold_range"][0])
    hi = float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_splits = [
        s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi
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

        etas = compute_etas(counts, bin_centres, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))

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
        pooled_counts = [
            math.fsum(float(data["tiles"][idx]["counts"][b]) for idx in selected_tiles)
            for b in range(B)
        ]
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
