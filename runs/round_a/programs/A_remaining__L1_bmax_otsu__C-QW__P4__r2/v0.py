#!/usr/bin/env python3
"""Tile-based Bmax-Otsu thresholding.

Reads ``input.json`` from the current working directory and writes
``result.json`` to the same directory.

Algorithm
---------
1. Eligibility : a tile is eligible when 2 * valid_pixels >= tile_pixels.
2. Bmax        : for each eligible tile, Bmax = max over defined candidate
                 splits s (lo <= bin_edges[s+1] <= hi) of the normalised
                 between-class variance
                     eta(s) = P0 * P1 * (m0 - m1)**2 / sigmaT**2 .
                 Bmax is null for ineligible tiles, tiles whose eta is
                 undefined (total count 0, or fewer than two bins with a
                 positive count) and tiles with no defined candidate.
3. Selection   : Bmax is not null and Bmax > bmax_cutoff (strictly).
4. Pooling     : counts of the selected tiles are summed bin by bin.
5. Otsu split  : on the pooled histogram take the split maximising eta,
                 breaking near-ties by the smallest s with
                 eta(s) >= eta_max - 1e-12; threshold = bin_edges[s+1],
                 criterion = eta(s).

Only the Python standard library and NumPy are used.
"""

import json
import math
import os
import sys

import numpy as np

INPUT_PATH = "input.json"
OUTPUT_PATH = "result.json"

TIE_EPS = 1e-12

REQUIRED_INPUT_KEYS = ("bin_edges", "tiles", "bmax_cutoff", "threshold_range")
REQUIRED_TILE_KEYS = ("counts", "valid_pixels", "tile_pixels")


# --------------------------------------------------------------------------- #
# output helpers
# --------------------------------------------------------------------------- #
def invalid_result():
    """Result document used for incompatible / malformed input."""
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def clean(value):
    """Convert NumPy scalars to plain Python and replace non-finite floats."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def write_result(result):
    document = clean(result)
    text = json.dumps(document, allow_nan=False)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        handle.write(text)


# --------------------------------------------------------------------------- #
# input validation / parsing
# --------------------------------------------------------------------------- #
def is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def parse_input(data):
    """Return the parsed problem as a dict, or None when the input is invalid."""
    if not isinstance(data, dict):
        return None
    for key in REQUIRED_INPUT_KEYS:
        if key not in data:
            return None

    edges_raw = data["bin_edges"]
    tiles_raw = data["tiles"]
    cutoff_raw = data["bmax_cutoff"]
    range_raw = data["threshold_range"]

    if not isinstance(edges_raw, (list, tuple)):
        return None
    if not isinstance(tiles_raw, (list, tuple)):
        return None
    if not isinstance(range_raw, (list, tuple)) or len(range_raw) != 2:
        return None
    if not is_finite_number(cutoff_raw):
        return None
    if not (is_finite_number(range_raw[0]) and is_finite_number(range_raw[1])):
        return None

    # bin edges: B + 1 strictly increasing finite numbers, B >= 1
    if len(edges_raw) < 2:
        return None
    if not all(is_finite_number(edge) for edge in edges_raw):
        return None
    edges = np.array([float(edge) for edge in edges_raw], dtype=float)
    if not np.all(np.diff(edges) > 0.0):
        return None

    n_bins = int(edges.size - 1)
    if len(tiles_raw) == 0:
        return None

    tiles = []
    for tile_raw in tiles_raw:
        if not isinstance(tile_raw, dict):
            return None
        for key in REQUIRED_TILE_KEYS:
            if key not in tile_raw:
                return None

        counts_raw = tile_raw["counts"]
        # incompatible array lengths
        if not isinstance(counts_raw, (list, tuple)):
            return None
        if len(counts_raw) != n_bins:
            return None
        if not all(is_finite_number(count) for count in counts_raw):
            return None
        counts = np.array([float(count) for count in counts_raw], dtype=float)
        # negative counts
        if np.any(counts < 0.0):
            return None

        valid_raw = tile_raw["valid_pixels"]
        total_raw = tile_raw["tile_pixels"]
        if not is_finite_number(valid_raw) or not is_finite_number(total_raw):
            return None
        valid_pixels = float(valid_raw)
        tile_pixels = float(total_raw)
        # tile_pixels must be positive and valid_pixels <= tile_pixels
        if not (tile_pixels > 0.0):
            return None
        if valid_pixels < 0.0 or valid_pixels > tile_pixels:
            return None

        tiles.append((counts, valid_pixels, tile_pixels))

    return {
        "edges": edges,
        "tiles": tiles,
        "cutoff": float(cutoff_raw),
        "lo": float(range_raw[0]),
        "hi": float(range_raw[1]),
    }


# --------------------------------------------------------------------------- #
# Otsu machinery
# --------------------------------------------------------------------------- #
def candidate_splits(edges, lo, hi):
    """Splits s = 0 .. B-2 whose threshold edge_(s+1) lies in [lo, hi]."""
    return [s for s in range(int(edges.size) - 1) if lo <= float(edges[s + 1]) <= hi]


def eta_pairs(counts, centers, splits):
    """Defined (split, eta) pairs of one histogram, in ascending split order.

    Returns ``None`` when the normalised between-class variance of the whole
    histogram is undefined (total count 0, or fewer than two bins with a
    positive count).  Candidate splits whose class count is zero are skipped.
    """
    total = float(np.sum(counts))
    if not (total > 0.0):
        return None
    if int(np.count_nonzero(counts > 0.0)) < 2:
        return None

    total_x = float(np.dot(counts, centers))
    mean = total_x / total
    variance = float(np.dot(counts, (centers - mean) ** 2)) / total
    if not (variance > 0.0):
        # Cannot happen for valid input (distinct centres, >= 2 positive bins);
        # kept purely as a defensive guard against division by zero.
        return None

    cumulative_count = np.concatenate(([0.0], np.cumsum(counts)))
    cumulative_moment = np.concatenate(([0.0], np.cumsum(counts * centers)))

    pairs = []
    for split in splits:
        count0 = float(cumulative_count[split + 1])
        count1 = total - count0
        if count0 <= 0.0 or count1 <= 0.0:
            continue  # undefined candidate
        mean0 = float(cumulative_moment[split + 1]) / count0
        mean1 = (total_x - float(cumulative_moment[split + 1])) / count1
        p0 = count0 / total
        p1 = count1 / total
        eta = p0 * p1 * (mean0 - mean1) ** 2 / variance
        pairs.append((int(split), float(eta)))
    return pairs


def no_bimodal_result(tile_bmax):
    return {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def solve(problem):
    edges = problem["edges"]
    lo = problem["lo"]
    hi = problem["hi"]
    cutoff = problem["cutoff"]
    tiles = problem["tiles"]

    n_bins = int(edges.size) - 1
    centers = (edges[:-1] + edges[1:]) / 2.0
    splits = candidate_splits(edges, lo, hi)

    tile_bmax = []
    selected_tiles = []
    for index, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
        # 1. eligibility: at least half of the tile pixels are valid
        if 2.0 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        # 2. Bmax over the defined candidates of this tile
        pairs = eta_pairs(counts, centers, splits)
        if pairs is None or len(pairs) == 0:
            tile_bmax.append(None)
            continue
        bmax = max(eta for _, eta in pairs)
        tile_bmax.append(bmax)
        # 3. selection (strictly greater than the cutoff)
        if bmax > cutoff:
            selected_tiles.append(index)

    if not selected_tiles:
        return no_bimodal_result(tile_bmax)

    # 4. pooling: sum the counts of all selected tiles bin by bin
    pooled = np.zeros(n_bins, dtype=float)
    for index in selected_tiles:
        pooled = pooled + tiles[index][0]

    # 5. Otsu split on the pooled histogram
    pooled_pairs = eta_pairs(pooled, centers, splits)
    if pooled_pairs is None or len(pooled_pairs) == 0:
        return no_bimodal_result(tile_bmax)

    eta_max = max(eta for _, eta in pooled_pairs)
    split_index = None
    criterion = None
    for split, eta in pooled_pairs:  # ascending split order
        if eta >= eta_max - TIE_EPS:
            split_index = split
            criterion = eta
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(index) for index in selected_tiles],
        "split_index": int(split_index),
        "threshold": float(edges[split_index + 1]),
        "criterion": float(criterion),
    }


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    problem = parse_input(data)
    if problem is None:
        write_result(invalid_result())
        return 0

    write_result(solve(problem))
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:  # never crash: report malformed input instead
        try:
            write_result(invalid_result())
        except Exception:
            pass
        exit_code = 0
    sys.exit(exit_code)
