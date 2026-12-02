from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def is_valid_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def write_output(data: dict[str, Any]) -> None:
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def invalid_input_response() -> dict[str, Any]:
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def validate_input(data: Any) -> bool:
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

    num_bins = len(bin_edges) - 1

    bmax_cutoff = data["bmax_cutoff"]
    if not is_valid_number(bmax_cutoff):
        return False
    if not (0.0 < float(bmax_cutoff) < 1.0):
        return False

    threshold_range = data["threshold_range"]
    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    if not (is_valid_number(threshold_range[0]) and is_valid_number(threshold_range[1])):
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
        if not isinstance(counts, list) or len(counts) != num_bins:
            return False
        if not all(is_valid_number(c) and float(c) >= 0.0 for c in counts):
            return False

        vp = tile["valid_pixels"]
        tp = tile["tile_pixels"]
        if not (is_valid_int(vp) and is_valid_int(tp)):
            return False
        if tp <= 0 or vp < 0 or vp > tp:
            return False

    return True


def compute_eta_candidates(
    counts: np.ndarray,
    centers: np.ndarray,
    candidate_splits: list[int],
) -> dict[int, float]:
    positive_bins = int(np.sum(counts > 0.0))
    total_count = float(np.sum(counts))
    if total_count <= 0.0 or positive_bins < 2 or not candidate_splits:
        return {}

    mean_total = float(np.sum(counts * centers) / total_count)
    var_total = float(np.sum(counts * (centers - mean_total) ** 2) / total_count)
    if var_total <= 0.0 or not math.isfinite(var_total):
        return {}

    etas: dict[int, float] = {}
    for s in candidate_splits:
        c0 = counts[: s + 1]
        c1 = counts[s + 1 :]
        n0 = float(np.sum(c0))
        n1 = float(np.sum(c1))
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total_count
        p1 = n1 / total_count
        m0 = float(np.sum(c0 * centers[: s + 1]) / n0)
        m1 = float(np.sum(c1 * centers[s + 1 :]) / n1)
        eta = (p0 * p1 * (m0 - m1) ** 2) / var_total
        if math.isfinite(eta):
            etas[s] = float(eta)

    return etas


def main() -> None:
    input_path = Path("input.json")
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_output(invalid_input_response())
        return

    if not validate_input(data):
        write_output(invalid_input_response())
        return

    bin_edges = [float(x) for x in data["bin_edges"]]
    edges_arr = np.asarray(bin_edges, dtype=np.float64)
    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])
    num_bins = len(centers)

    lo = float(data["threshold_range"][0])
    hi = float(data["threshold_range"][1])
    bmax_cutoff = float(data["bmax_cutoff"])

    candidate_splits = [
        s for s in range(num_bins - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []
    pooled_counts = np.zeros(num_bins, dtype=np.float64)

    for idx, tile in enumerate(data["tiles"]):
        vp = int(tile["valid_pixels"])
        tp = int(tile["tile_pixels"])
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        counts = np.asarray([float(c) for c in tile["counts"]], dtype=np.float64)
        etas = compute_eta_candidates(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)

        if bmax_val > bmax_cutoff:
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

    pooled_etas = compute_eta_candidates(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        write_output(
            {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": selected_tiles,
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
        )
        return

    eta_max = max(pooled_etas.values())
    chosen_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
    threshold = float(bin_edges[chosen_s + 1])
    criterion = float(pooled_etas[chosen_s])

    write_output(
        {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": int(chosen_s),
            "threshold": threshold,
            "criterion": criterion,
        }
    )


if __name__ == "__main__":
    main()
