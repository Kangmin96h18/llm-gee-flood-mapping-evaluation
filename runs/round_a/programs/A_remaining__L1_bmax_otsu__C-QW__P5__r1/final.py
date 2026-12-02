#!/usr/bin/env python3
"""Tile-based Bmax-Otsu thresholding on precomputed per-tile histograms.

Reads  : input.json  (current working directory)
Writes : result.json (current working directory)

Only the Python standard library and NumPy are used.  No network access.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

IN_PATH = Path("input.json")
OUT_PATH = Path("result.json")

TIE_EPS = 1e-12

FIELDS = ("status", "tile_bmax", "selected_tiles", "split_index",
          "threshold", "criterion")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_finite_float(value):
    """Return value as a finite float, or None if that is impossible."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        if math.isfinite(f):
            return f
        return None
    if isinstance(value, str):
        return None
    try:  # e.g. numpy scalars
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(f):
        return f
    return None


def _is_sequence(value):
    return isinstance(value, (list, tuple))


class InvalidInput(Exception):
    """Raised for structurally / numerically incompatible input."""


def parse_input(data):
    """Validate and normalise the input, raising InvalidInput when bad."""
    if not isinstance(data, dict):
        raise InvalidInput("top level JSON object expected")

    for key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if key not in data:
            raise InvalidInput("missing field: %s" % key)

    # ---- bin edges --------------------------------------------------------
    raw_edges = data["bin_edges"]
    if not _is_sequence(raw_edges):
        raise InvalidInput("bin_edges must be a list")
    edges = []
    for value in raw_edges:
        f = _as_finite_float(value)
        if f is None:
            raise InvalidInput("bin_edges entries must be finite numbers")
        edges.append(f)
    if len(edges) < 2:
        raise InvalidInput("bin_edges needs at least two entries")
    for a, b in zip(edges[:-1], edges[1:]):
        if not b > a:
            raise InvalidInput("bin_edges must be strictly increasing")

    n_bins = len(edges) - 1

    # ---- bmax cutoff ------------------------------------------------------
    cutoff = _as_finite_float(data["bmax_cutoff"])
    if cutoff is None:
        raise InvalidInput("bmax_cutoff must be a finite number")

    # ---- threshold range --------------------------------------------------
    raw_range = data["threshold_range"]
    if not _is_sequence(raw_range) or len(raw_range) != 2:
        raise InvalidInput("threshold_range must be a pair")
    lo = _as_finite_float(raw_range[0])
    hi = _as_finite_float(raw_range[1])
    if lo is None or hi is None:
        raise InvalidInput("threshold_range entries must be finite numbers")

    # ---- tiles ------------------------------------------------------------
    raw_tiles = data["tiles"]
    if not _is_sequence(raw_tiles):
        raise InvalidInput("tiles must be a list")

    tiles = []
    for raw_tile in raw_tiles:
        if not isinstance(raw_tile, dict):
            raise InvalidInput("each tile must be an object")
        for key in ("counts", "valid_pixels", "tile_pixels"):
            if key not in raw_tile:
                raise InvalidInput("tile field missing: %s" % key)

        raw_counts = raw_tile["counts"]
        if not _is_sequence(raw_counts):
            raise InvalidInput("counts must be a list")
        if len(raw_counts) != n_bins:
            raise InvalidInput("counts length incompatible with bin_edges")
        counts = []
        for value in raw_counts:
            f = _as_finite_float(value)
            if f is None:
                raise InvalidInput("counts entries must be finite numbers")
            if f < 0.0:
                raise InvalidInput("counts entries must be non-negative")
            counts.append(f)

        valid_pixels = _as_finite_float(raw_tile["valid_pixels"])
        tile_pixels = _as_finite_float(raw_tile["tile_pixels"])
        if valid_pixels is None or tile_pixels is None:
            raise InvalidInput("pixel counts must be finite numbers")
        if tile_pixels <= 0.0:
            raise InvalidInput("tile_pixels must be positive")
        if valid_pixels < 0.0:
            raise InvalidInput("valid_pixels must be non-negative")
        if valid_pixels > tile_pixels:
            raise InvalidInput("valid_pixels exceeds tile_pixels")

        tiles.append((counts, valid_pixels, tile_pixels))

    return edges, n_bins, cutoff, lo, hi, tiles


def histogram_eta(counts, centres, edges, lo, hi):
    """Candidate splits and their normalised between-class variance.

    Returns None when the histogram's eta is undefined (total count zero or
    fewer than two bins with a positive count, i.e. sigma_T^2 exactly zero).
    Otherwise returns (split_indices, eta_values) restricted to defined
    candidate splits whose threshold edge lies in [lo, hi].
    """
    counts = np.asarray(counts, dtype=np.float64)
    n_bins = counts.size

    total = float(counts.sum())
    if not math.isfinite(total) or total <= 0.0:
        return None
    if int(np.count_nonzero(counts > 0.0)) < 2:
        return None

    centres = np.asarray(centres, dtype=np.float64)
    mean = float(np.dot(counts, centres) / total)
    if not math.isfinite(mean):
        return None
    dev = centres - mean
    sigma_t2 = float(np.dot(counts, dev * dev) / total)
    if not math.isfinite(sigma_t2) or sigma_t2 <= 0.0:
        return None

    cum_w = np.concatenate(([0.0], np.cumsum(counts)))
    cum_wx = np.concatenate(([0.0], np.cumsum(counts * centres)))
    sum_wx = float(cum_wx[n_bins])

    split_indices = []
    eta_values = []
    for s in range(n_bins - 1):
        edge = float(edges[s + 1])
        if edge < lo or edge > hi:
            continue
        w0 = float(cum_w[s + 1])
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue  # class with zero total count -> undefined candidate
        wx0 = float(cum_wx[s + 1])
        m0 = wx0 / w0
        m1 = (sum_wx - wx0) / w1
        if not (math.isfinite(m0) and math.isfinite(m1)):
            continue
        eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / sigma_t2
        if not math.isfinite(eta):
            continue
        split_indices.append(s)
        eta_values.append(eta)

    return split_indices, eta_values


def compute(edges, n_bins, cutoff, lo, hi, tiles):
    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]

    tile_bmax = []
    selected_tiles = []
    pooled = np.zeros(n_bins, dtype=np.float64)

    for index, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
        bmax = None
        # eligibility: at least half of the tile pixels are valid
        if 2.0 * valid_pixels >= tile_pixels:
            result = histogram_eta(counts, centres, edges, lo, hi)
            if result is not None:
                _, eta_values = result
                if eta_values:
                    bmax = float(max(eta_values))
        tile_bmax.append(bmax)

        if bmax is not None and bmax > cutoff:
            selected_tiles.append(int(index))
            pooled += np.asarray(counts, dtype=np.float64)

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled_result = histogram_eta(pooled.tolist(), centres, edges, lo, hi)
    if pooled_result is None or not pooled_result[1]:
        # Cannot happen when at least one tile was selected, but stay safe.
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    split_indices, eta_values = pooled_result
    eta_max = max(eta_values)
    chosen = 0
    for j, value in enumerate(eta_values):
        if value >= eta_max - TIE_EPS:
            chosen = j
            break
    s = int(split_indices[chosen])

    return {
        "status": "OK",
        "tile_bmax": [None if v is None else float(v) for v in tile_bmax],
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": s,
        "threshold": float(edges[s + 1]),
        "criterion": float(eta_values[chosen]),
    }


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def write_result(result):
    payload = {key: result.get(key) for key in FIELDS}
    text = json.dumps(payload, allow_nan=False, indent=2)
    OUT_PATH.write_text(text + "\n", encoding="utf-8")


def main():
    try:
        data = json.loads(IN_PATH.read_text(encoding="utf-8"))
    except Exception:
        write_result(invalid_result())
        return 0

    try:
        edges, n_bins, cutoff, lo, hi, tiles = parse_input(data)
    except Exception:
        write_result(invalid_result())
        return 0

    try:
        result = compute(edges, n_bins, cutoff, lo, hi, tiles)
    except Exception:
        write_result(invalid_result())
        return 0

    write_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
