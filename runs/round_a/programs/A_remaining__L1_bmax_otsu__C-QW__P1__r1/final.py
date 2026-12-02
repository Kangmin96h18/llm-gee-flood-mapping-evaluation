import json
import math
import sys

import numpy as np


def write_result(result):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f)
    sys.exit(0)


def write_invalid():
    write_result({
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    })


def compute_eta_for_split(counts, centres, total_count, sigma_T_sq, s):
    """Return η(s) or None if the candidate is undefined."""
    total_0 = float(np.sum(counts[:s + 1]))
    total_1 = float(np.sum(counts[s + 1:]))
    if total_0 == 0.0 or total_1 == 0.0:
        return None
    P0 = total_0 / total_count
    P1 = total_1 / total_count
    m0 = float(np.sum(counts[:s + 1] * centres[:s + 1])) / total_0
    m1 = float(np.sum(counts[s + 1:] * centres[s + 1:])) / total_1
    eta = P0 * P1 * (m0 - m1) ** 2 / sigma_T_sq
    return float(eta)


def main():
    # ---- load input ----
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_invalid()

    # ---- validate & extract ----
    try:
        bin_edges = data["bin_edges"]
        tiles = data["tiles"]
        bmax_cutoff = data["bmax_cutoff"]
        threshold_range = data["threshold_range"]
    except (KeyError, TypeError):
        write_invalid()

    try:
        if not isinstance(bin_edges, list):
            write_invalid()
        if not isinstance(tiles, list) or len(tiles) == 0:
            write_invalid()
        if not isinstance(threshold_range, (list, tuple)) or len(threshold_range) != 2:
            write_invalid()

        Bp1 = len(bin_edges)
        B = Bp1 - 1
        if B < 1:
            write_invalid()

        for v in bin_edges:
            if not (isinstance(v, (int, float)) and math.isfinite(v)):
                write_invalid()
        for i in range(B):
            if bin_edges[i] >= bin_edges[i + 1]:
                write_invalid()

        if not (isinstance(bmax_cutoff, (int, float)) and math.isfinite(bmax_cutoff)):
            write_invalid()
        if not (0 < bmax_cutoff < 1):
            write_invalid()

        lo = threshold_range[0]
        hi = threshold_range[1]
        if not (isinstance(lo, (int, float)) and math.isfinite(lo)):
            write_invalid()
        if not (isinstance(hi, (int, float)) and math.isfinite(hi)):
            write_invalid()
        if lo > hi:
            write_invalid()

        for tile in tiles:
            if not isinstance(tile, dict):
                write_invalid()
            counts = tile["counts"]
            valid_pixels = tile["valid_pixels"]
            tile_pixels = tile["tile_pixels"]

            if not isinstance(counts, list) or len(counts) != B:
                write_invalid()
            for c in counts:
                if not (isinstance(c, (int, float)) and math.isfinite(c) and c >= 0):
                    write_invalid()

            if not isinstance(valid_pixels, (int, float)):
                write_invalid()
            if not isinstance(tile_pixels, (int, float)):
                write_invalid()
            vp = int(valid_pixels)
            tp = int(tile_pixels)
            if vp < 0 or tp <= 0 or vp > tp:
                write_invalid()

    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        write_invalid()

    # ---- precompute ----
    edges = np.array(bin_edges, dtype=np.float64)
    centres = (edges[:-1] + edges[1:]) / 2.0

    candidate_splits = []
    for s in range(B - 1):
        if lo <= edges[s + 1] <= hi:
            candidate_splits.append(s)

    # ---- per-tile Bmax ----
    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        counts = np.array(tile["counts"], dtype=np.float64)
        vp = int(tile["valid_pixels"])
        tp = int(tile["tile_pixels"])

        # eligibility
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        total_count = float(np.sum(counts))
        if total_count == 0.0:
            tile_bmax.append(None)
            continue

        if int(np.sum(counts > 0)) < 2:
            tile_bmax.append(None)
            continue

        mean_all = float(np.sum(counts * centres)) / total_count
        sigma_T_sq = float(np.sum(counts * (centres - mean_all) ** 2)) / total_count

        best_eta = None
        for s in candidate_splits:
            eta = compute_eta_for_split(counts, centres, total_count, sigma_T_sq, s)
            if eta is not None:
                if best_eta is None or eta > best_eta:
                    best_eta = eta

        if best_eta is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(best_eta)
            if best_eta > bmax_cutoff:
                selected_tiles.append(idx)

    # ---- no selected tile ----
    if len(selected_tiles) == 0:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })

    # ---- pool counts ----
    pooled = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled += np.array(tiles[idx]["counts"], dtype=np.float64)

    total_count = float(np.sum(pooled))
    if total_count == 0.0 or int(np.sum(pooled > 0)) < 2:
        # Extremely unlikely given selection criteria; treat as no bimodal tile
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })

    mean_all = float(np.sum(pooled * centres)) / total_count
    sigma_T_sq = float(np.sum(pooled * (centres - mean_all) ** 2)) / total_count

    # ---- Otsu on pooled histogram ----
    etas = {}
    for s in candidate_splits:
        eta = compute_eta_for_split(pooled, centres, total_count, sigma_T_sq, s)
        if eta is not None:
            etas[s] = eta

    if len(etas) == 0:
        write_result({
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        })

    eta_max = max(etas.values())

    # smallest s with η(s) ≥ η_max − 1e-12
    final_s = None
    for s in sorted(etas.keys()):
        if etas[s] >= eta_max - 1e-12:
            final_s = s
            break

    write_result({
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(final_s),
        "threshold": float(edges[final_s + 1]),
        "criterion": float(etas[final_s]),
    })


if __name__ == "__main__":
    main()
