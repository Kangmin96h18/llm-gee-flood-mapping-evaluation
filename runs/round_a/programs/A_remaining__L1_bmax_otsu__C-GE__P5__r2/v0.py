import json
import math
from pathlib import Path
import numpy as np


def is_real_number(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    return False


def is_strict_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def write_output(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def write_invalid():
    write_output(
        {
            "status": "INVALID_INPUT",
            "tile_bmax": None,
            "selected_tiles": None,
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    )


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required = {"bin_edges", "tiles", "bmax_cutoff", "threshold_range"}
    if not required.issubset(data.keys()):
        return False

    bin_edges = data["bin_edges"]
    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_real_number(e) for e in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (float(bin_edges[i]) < float(bin_edges[i + 1])):
            return False

    B = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_real_number(bmax_cutoff):
        return False
    if not (0.0 < float(bmax_cutoff) < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    if not (is_real_number(threshold_range[0]) and is_real_number(threshold_range[1])):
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
        vp = tile["valid_pixels"]
        tp = tile["tile_pixels"]
        if not isinstance(counts, list) or len(counts) != B:
            return False
        for c in counts:
            if not is_real_number(c) or float(c) < 0.0:
                return False
        if not (is_strict_int(vp) and is_strict_int(tp)):
            return False
        if tp <= 0 or vp < 0 or vp > tp:
            return False
        # Optional check: counts sum to at most valid_pixels (allow small float tolerance just in case fractional counts sum near vp)
        if sum(float(c) for c in counts) > float(vp) + 1e-9:
            return False

    return True


def compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(np.sum(counts))
    if total <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    p = counts / total
    mu_T = float(np.sum(p * centers))
    sigma_T_sq = float(np.sum(p * ((centers - mu_T) ** 2)))
    if sigma_T_sq <= 0.0:
        return {}

    etas = {}
    for s in candidate_splits:
        c0 = counts[: s + 1]
        c1 = counts[s + 1 :]
        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        P0 = w0 / total
        P1 = w1 / total
        m0 = float(np.sum(c0 * centers[: s + 1])) / w0
        m1 = float(np.sum(c1 * centers[s + 1 :])) / w1
        eta = (P0 * P1 * ((m0 - m1) ** 2)) / sigma_T_sq
        etas[s] = float(eta)
    return etas


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        write_invalid()
        return

    if not validate_input(data):
        write_invalid()
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    B = len(bin_edges) - 1
    centers = np.array(
        [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)], dtype=np.float64
    )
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
        counts = np.array([float(c) for c in tile["counts"]], dtype=np.float64)

        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        etas = compute_etas(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
            selected_tiles.append(int(idx))
            pooled_counts += counts

    if not selected_tiles:
        write_output(
            {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
        )
        return

    pooled_etas = compute_etas(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        write_output(
            {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
        )
        return

    eta_max = max(pooled_etas.values())
    chosen_s = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    write_output(
        {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": int(chosen_s),
            "threshold": float(bin_edges[chosen_s + 1]),
            "criterion": float(pooled_etas[chosen_s]),
        }
    )


if __name__ == "__main__":
    main()
