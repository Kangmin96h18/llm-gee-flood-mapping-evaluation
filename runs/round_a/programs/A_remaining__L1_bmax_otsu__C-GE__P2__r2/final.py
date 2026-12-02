import json
import math
from pathlib import Path
import numpy as np


def is_valid_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def is_valid_int(val):
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, np.integer)):
        return True
    return False


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required_keys = {"bin_edges", "tiles", "bmax_cutoff", "threshold_range"}
    if not required_keys.issubset(data.keys()):
        return False

    bin_edges = data["bin_edges"]
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_valid_number(x) for x in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if float(bin_edges[i]) >= float(bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_valid_number(bmax_cutoff):
        return False
    if not (0.0 < float(bmax_cutoff) < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    if not all(is_valid_number(x) for x in threshold_range):
        return False
    if float(threshold_range[0]) > float(threshold_range[1]):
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
        if not isinstance(counts, list) or len(counts) != B:
            return False
        if not all(is_valid_number(c) and float(c) >= 0.0 for c in counts):
            return False

        vp = tile["valid_pixels"]
        tp = tile["tile_pixels"]
        if not (is_valid_int(vp) and is_valid_int(tp)):
            return False
        vp_int = int(vp)
        tp_int = int(tp)
        if tp_int <= 0 or vp_int < 0 or vp_int > tp_int:
            return False

    return True


def compute_etas(counts, bin_centres, candidate_indices):
    B = len(counts)
    if B < 2 or len(candidate_indices) == 0:
        return None

    pos_bins = sum(1 for c in counts if c > 0.0)
    total_count = float(np.sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return None

    mean_total = float(np.dot(counts, bin_centres)) / total_count
    var_total = float(np.dot(counts, (bin_centres - mean_total) ** 2)) / total_count
    if var_total <= 0.0:
        return None

    cum_counts = np.cumsum(counts, dtype=np.float64)
    cum_weighted = np.cumsum(counts * bin_centres, dtype=np.float64)
    total_weighted = cum_weighted[-1]

    etas = {}
    for s in candidate_indices:
        n0 = float(cum_counts[s])
        n1 = float(total_count - n0)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total_count
        p1 = n1 / total_count
        m0 = float(cum_weighted[s]) / n0
        m1 = float(total_weighted - cum_weighted[s]) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
        etas[s] = float(eta)

    if not etas:
        return None
    return etas


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        data = None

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

    bin_edges = np.array([float(x) for x in data["bin_edges"]], dtype=np.float64)
    B = len(bin_edges) - 1
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    lo = float(data["threshold_range"][0])
    hi = float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_indices = [
        s for s in range(B - 1)
        if lo <= float(bin_edges[s + 1]) <= hi
    ]

    tile_bmax = []
    selected_tiles = []
    pooled_counts = np.zeros(B, dtype=np.float64)

    for idx, tile in enumerate(data["tiles"]):
        vp = int(tile["valid_pixels"])
        tp = int(tile["tile_pixels"])
        counts = np.array([float(c) for c in tile["counts"]], dtype=np.float64)

        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, bin_centres, candidate_indices)
        if etas is None:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)

        if bmax_val > bmax_cutoff:
            selected_tiles.append(int(idx))
            pooled_counts += counts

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

    pooled_etas = compute_etas(pooled_counts, bin_centres, candidate_indices)
    if pooled_etas is None:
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
        "split_index": int(chosen_s),
        "threshold": threshold,
        "criterion": criterion,
    })


if __name__ == "__main__":
    main()
