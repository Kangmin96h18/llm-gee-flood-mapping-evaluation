import json
import math
from pathlib import Path


def is_valid_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_valid_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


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
        if not is_valid_number(x):
            return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    b = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_valid_number(bmax_cutoff) or not (0 < bmax_cutoff < 1):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    lo, hi = threshold_range
    if not is_valid_number(lo) or not is_valid_number(hi) or not (lo <= hi):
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

        if not isinstance(counts, list) or len(counts) != b:
            return False
        for c in counts:
            if not is_valid_number(c) or c < 0:
                return False

        if not is_valid_int(valid_pixels) or not is_valid_int(tile_pixels):
            return False
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return False

    return True


def compute_candidate_etas(counts, centres, candidate_splits):
    b = len(counts)
    pos_bins = sum(1 for c in counts if c > 0)
    total = float(sum(counts))
    if total == 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    mean_total = sum(c * x for c, x in zip(counts, centres)) / total
    var_total = sum(c * ((x - mean_total) ** 2) for c, x in zip(counts, centres)) / total
    if var_total <= 0.0:
        return {}

    etas = {}
    for s in candidate_splits:
        c0 = counts[: s + 1]
        c1 = counts[s + 1 :]
        n0 = float(sum(c0))
        n1 = float(sum(c1))
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = sum(c * x for c, x in zip(c0, centres[: s + 1])) / n0
        m1 = sum(c * x for c, x in zip(c1, centres[s + 1 :])) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
        etas[s] = float(eta)

    return etas


def main():
    input_path = Path("input.json")
    output_path = Path("result.json")

    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception:
        data = None

    if not validate_input(data):
        result = {
            "status": "INVALID_INPUT",
            "tile_bmax": None,
            "selected_tiles": None,
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
        output_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    b = len(bin_edges) - 1
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(b)]
    lo, hi = float(data["threshold_range"][0]), float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_splits = [
        s for s in range(b - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = [0.0] * b

    for idx, tile in enumerate(data["tiles"]):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = [float(c) for c in tile["counts"]]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = compute_candidate_etas(counts, centres, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)

        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))
            for i in range(b):
                pooled_counts[i] += counts[i]

    if not selected_tiles:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
        output_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return

    pooled_etas = compute_candidate_etas(pooled_counts, centres, candidate_splits)
    if not pooled_etas:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
        output_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return

    eta_max = max(pooled_etas.values())
    best_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)

    result = {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(best_s),
        "threshold": float(bin_edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }
    output_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
