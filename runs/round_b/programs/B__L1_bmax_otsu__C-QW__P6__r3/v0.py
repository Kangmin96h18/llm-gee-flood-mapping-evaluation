"""Task L1: tile-based Bmax-Otsu thresholding on precomputed histograms."""

import json
import math
import sys
from pathlib import Path

import numpy as np

TOL = 1e-12


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def no_bimodal_result(tile_bmax):
    return {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def is_finite_number(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def is_integer_value(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    return isinstance(x, float) and math.isfinite(x) and x.is_integer()


def validate(data):
    """Return parsed inputs or None if the input is structurally invalid."""
    if not isinstance(data, dict):
        return None
    edges = data.get("bin_edges")
    tiles = data.get("tiles")
    cutoff = data.get("bmax_cutoff")
    trange = data.get("threshold_range")

    if not isinstance(edges, list) or len(edges) < 2:
        return None
    if not all(is_finite_number(e) for e in edges):
        return None
    edges_f = [float(e) for e in edges]
    if any(b <= a for a, b in zip(edges_f, edges_f[1:])):
        return None

    if not is_finite_number(cutoff):
        return None
    cutoff_f = float(cutoff)
    if not (0.0 < cutoff_f < 1.0):
        return None

    if not isinstance(trange, list) or len(trange) != 2:
        return None
    if not all(is_finite_number(v) for v in trange):
        return None
    lo, hi = float(trange[0]), float(trange[1])
    if lo > hi:
        return None

    if not isinstance(tiles, list) or len(tiles) == 0:
        return None

    B = len(edges_f) - 1
    parsed_tiles = []
    for tile in tiles:
        if not isinstance(tile, dict):
            return None
        counts = tile.get("counts")
        valid_pixels = tile.get("valid_pixels")
        tile_pixels = tile.get("tile_pixels")
        if not isinstance(counts, list) or len(counts) != B:
            return None
        if not all(is_finite_number(c) and float(c) >= 0.0 for c in counts):
            return None
        if not is_integer_value(valid_pixels) or not is_integer_value(tile_pixels):
            return None
        valid_pixels = int(valid_pixels)
        tile_pixels = int(tile_pixels)
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return None
        parsed_tiles.append((np.array(counts, dtype=float), valid_pixels, tile_pixels))

    return edges_f, parsed_tiles, cutoff_f, (lo, hi)


def hist_stats(counts, centers):
    """Total count and population variance; (None, None) when eta is undefined."""
    total = float(np.sum(counts))
    if not math.isfinite(total) or total <= 0.0:
        return None, None
    # Undefined when fewer than two bins carry positive count (sigma_T^2 exactly zero).
    if int(np.count_nonzero(counts > 0.0)) < 2:
        return None, None
    mean = float(np.dot(counts, centers)) / total
    sigma2 = float(np.dot(counts, (centers - mean) ** 2)) / total
    if not math.isfinite(sigma2) or sigma2 <= 0.0:
        return None, None
    return total, sigma2


def split_etas(counts, centers, cand, total, sigma2):
    """Vectorised eta(s) for candidate splits; NaN where a class count is zero."""
    eta = np.full(cand.size, np.nan, dtype=float)
    if cand.size == 0:
        return eta
    cum_c = np.concatenate(([0.0], np.cumsum(counts)))
    cum_m = np.concatenate(([0.0], np.cumsum(counts * centers)))
    c0 = cum_c[cand + 1]
    c1 = total - c0
    ok = (c0 > 0.0) & (c1 > 0.0)
    if np.any(ok):
        idx = cand[ok] + 1
        c0o = c0[ok]
        c1o = c1[ok]
        m0 = cum_m[idx] / c0o
        m1 = (cum_m[-1] - cum_m[idx]) / c1o
        eta[ok] = (c0o / total) * (c1o / total) * ((m0 - m1) ** 2) / sigma2
    return eta


def solve(data):
    parsed = validate(data)
    if parsed is None:
        return invalid_result()
    edges_f, tiles, cutoff, (lo, hi) = parsed

    edges = np.array(edges_f, dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    B = int(centers.size)

    # Candidate splits: s = 0 .. B-2 with lo <= edge[s+1] <= hi (inclusive).
    cand_list = [s for s in range(B - 1) if lo <= float(edges[s + 1]) <= hi]
    cand = np.array(cand_list, dtype=int)

    tile_bmax = []
    selected = []
    pooled = np.zeros(B, dtype=float)

    for i, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
        bmax = None
        if 2 * valid_pixels >= tile_pixels and cand.size > 0:
            total, sigma2 = hist_stats(counts, centers)
            if total is not None:
                eta = split_etas(counts, centers, cand, total, sigma2)
                eta = eta[np.isfinite(eta)]
                if eta.size > 0:
                    value = float(np.max(eta))
                    if math.isfinite(value):
                        bmax = value
        tile_bmax.append(bmax)
        if bmax is not None and bmax > cutoff:
            selected.append(i)
            pooled += counts

    if not selected:
        return no_bimodal_result(tile_bmax)

    # Pool the selected tiles bin by bin and run Otsu on the pooled histogram.
    total, sigma2 = hist_stats(pooled, centers)
    if total is None:
        return no_bimodal_result(tile_bmax)
    eta = split_etas(pooled, centers, cand, total, sigma2)
    finite = np.isfinite(eta)
    if not np.any(finite):
        return no_bimodal_result(tile_bmax)
    safe_eta = np.where(finite, eta, -np.inf)
    eta_max = float(np.max(safe_eta))
    # Smallest s with eta(s) >= eta_max - 1e-12.
    j = int(np.argmax(safe_eta >= eta_max - TOL))
    s = int(cand[j])
    criterion = float(eta[j])
    if not math.isfinite(criterion):
        criterion = eta_max

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": s,
        "threshold": float(edges[s + 1]),
        "criterion": criterion,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except Exception:
        result = invalid_result()
    try:
        text = json.dumps(result, allow_nan=False)
    except Exception:
        text = json.dumps(invalid_result(), allow_nan=False)
    Path("result.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
    sys.exit(0)
