#!/usr/bin/env python3
"""Tile-based Bmax-Otsu thresholding.

Reads input.json from the current working directory, computes per-tile Bmax
(maximum normalised between-class variance over candidate splits inside the
threshold range), selects bimodal tiles, pools their counts, runs Otsu on the
pooled histogram, and writes result.json.
"""

import json
import math
import sys

import numpy as np

TOL = 1e-12


def make_result(status, tile_bmax=None, selected_tiles=None, split_index=None,
                threshold=None, criterion=None):
    return {
        "status": status,
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def is_num(v):
    if isinstance(v, bool):
        return False
    if not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return None


def parse_and_validate(data):
    """Return (edges, tiles, cutoff, lo, hi) or None if the input is invalid."""
    if not isinstance(data, dict):
        return None
    for key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if key not in data:
            return None

    edges = data["bin_edges"]
    if not isinstance(edges, (list, tuple)) or len(edges) < 2:
        return None
    if not all(is_num(e) for e in edges):
        return None
    edges = [float(e) for e in edges]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        return None
    n_bins = len(edges) - 1

    tiles = data["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        return None
    parsed_tiles = []
    for t in tiles:
        if not isinstance(t, dict):
            return None
        if ("counts" not in t) or ("valid_pixels" not in t) or ("tile_pixels" not in t):
            return None
        counts = t["counts"]
        if not isinstance(counts, (list, tuple)) or len(counts) != n_bins:
            return None
        if not all(is_num(c) and float(c) >= 0.0 for c in counts):
            return None
        vp = as_int(t["valid_pixels"])
        tp = as_int(t["tile_pixels"])
        if vp is None or tp is None:
            return None
        if tp <= 0 or vp < 0 or vp > tp:
            return None
        parsed_tiles.append(([float(c) for c in counts], vp, tp))

    cutoff = data["bmax_cutoff"]
    if not is_num(cutoff):
        return None
    cutoff = float(cutoff)
    if not (0.0 < cutoff < 1.0):
        return None

    trange = data["threshold_range"]
    if not isinstance(trange, (list, tuple)) or len(trange) != 2:
        return None
    if not (is_num(trange[0]) and is_num(trange[1])):
        return None
    lo = float(trange[0])
    hi = float(trange[1])
    if lo > hi:
        return None

    return edges, parsed_tiles, cutoff, lo, hi


def eta_spectrum(counts, centres, cands):
    """List of (split, eta) for defined candidate splits, in ascending split order."""
    total = float(np.sum(counts))
    if total <= 0.0:
        return []
    if int(np.count_nonzero(counts > 0.0)) < 2:
        return []
    mu_t = float(np.dot(counts, centres)) / total
    sigma_t2 = float(np.dot(counts, (centres - mu_t) ** 2)) / total
    if not math.isfinite(sigma_t2) or sigma_t2 <= 0.0:
        return []
    cum_w = np.concatenate(([0.0], np.cumsum(counts)))
    cum_x = np.concatenate(([0.0], np.cumsum(counts * centres)))
    spectrum = []
    for s in cands:
        w0 = float(cum_w[s + 1])
        w1 = total - w0
        if w0 == 0.0 or w1 == 0.0:
            continue
        m0 = float(cum_x[s + 1]) / w0
        m1 = (float(cum_x[-1]) - float(cum_x[s + 1])) / w1
        eta = (w0 / total) * (w1 / total) * ((m0 - m1) ** 2) / sigma_t2
        if math.isfinite(eta):
            spectrum.append((s, eta))
    return spectrum


def solve(data):
    parsed = parse_and_validate(data)
    if parsed is None:
        return make_result("INVALID_INPUT")
    edges, tiles, cutoff, lo, hi = parsed
    n_bins = len(edges) - 1
    edges_np = np.asarray(edges, dtype=float)
    centres = 0.5 * (edges_np[:-1] + edges_np[1:])
    cands = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax = []
    selected = []
    pooled = np.zeros(n_bins, dtype=float)

    for idx, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
        arr = np.asarray(counts, dtype=float)
        if (2 * valid_pixels < tile_pixels) or (not cands):
            tile_bmax.append(None)
            continue
        spectrum = eta_spectrum(arr, centres, cands)
        if not spectrum:
            tile_bmax.append(None)
            continue
        bmax = max(eta for (s, eta) in spectrum)
        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(int(idx))
            pooled = pooled + arr

    if not selected:
        return make_result("NO_BIMODAL_TILE", tile_bmax=tile_bmax, selected_tiles=[])

    spectrum = eta_spectrum(pooled, centres, cands)
    if not spectrum:
        # Unreachable for a genuinely selected pool; defensive fallback.
        return make_result("NO_BIMODAL_TILE", tile_bmax=tile_bmax, selected_tiles=[])
    eta_max = max(eta for (s, eta) in spectrum)
    best_split = None
    best_eta = None
    for s, eta in spectrum:
        if eta >= eta_max - TOL:
            best_split = s
            best_eta = eta
            break
    return make_result(
        "OK",
        tile_bmax=tile_bmax,
        selected_tiles=selected,
        split_index=int(best_split),
        threshold=float(edges[best_split + 1]),
        criterion=float(best_eta),
    )


def sanitise(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, list):
        return [sanitise(x) for x in v]
    if isinstance(v, dict):
        return {k: sanitise(x) for k, x in v.items()}
    return v


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        result = solve(data)
    except Exception:
        result = make_result("INVALID_INPUT")
    try:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False)
    except Exception:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(sanitise(result), f, allow_nan=False)
    sys.exit(0)


if __name__ == "__main__":
    main()
