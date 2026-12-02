"""Tile-based Bmax-Otsu thresholding.

Reads input.json from the current working directory, computes per-tile Bmax
(maximum normalised between-class variance over in-range candidate splits),
selects bimodal tiles, pools their histograms and applies Otsu on the pooled
histogram. Writes result.json.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

SPLIT_TOL = 1e-12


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
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def is_finite_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    return False


def as_integer(v):
    if isinstance(v, bool):
        raise ValueError("boolean where integer expected")
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    raise ValueError("non-integer pixel count")


def parse_input(data):
    if not isinstance(data, dict):
        raise ValueError("input is not a JSON object")
    for key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if key not in data:
            raise ValueError("missing key: " + key)

    edges = data["bin_edges"]
    if not isinstance(edges, (list, tuple)) or len(edges) < 2:
        raise ValueError("bad bin_edges")
    if not all(is_finite_number(e) for e in edges):
        raise ValueError("non-finite or non-numeric bin edge")
    edges_arr = np.array([float(e) for e in edges], dtype=float)
    if np.any(np.diff(edges_arr) <= 0.0):
        raise ValueError("bin_edges not strictly increasing")
    n_bins = edges_arr.size - 1

    tiles = data["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("bad tiles")

    counts_list = []
    valid_list = []
    total_list = []
    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("tile is not an object")
        for key in ("counts", "valid_pixels", "tile_pixels"):
            if key not in tile:
                raise ValueError("tile missing key: " + key)
        counts = tile["counts"]
        if not isinstance(counts, (list, tuple)) or len(counts) != n_bins:
            raise ValueError("counts length incompatible with bin_edges")
        if not all(is_finite_number(c) for c in counts):
            raise ValueError("non-finite or non-numeric count")
        counts_arr = np.array([float(c) for c in counts], dtype=float)
        if np.any(counts_arr < 0.0):
            raise ValueError("negative count")
        vp = as_integer(tile["valid_pixels"])
        tp = as_integer(tile["tile_pixels"])
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError("bad valid_pixels/tile_pixels")
        counts_list.append(counts_arr)
        valid_list.append(vp)
        total_list.append(tp)

    cutoff = data["bmax_cutoff"]
    if not is_finite_number(cutoff) or not (0.0 < float(cutoff) < 1.0):
        raise ValueError("bmax_cutoff not strictly inside (0, 1)")

    trange = data["threshold_range"]
    if not isinstance(trange, (list, tuple)) or len(trange) != 2:
        raise ValueError("bad threshold_range")
    if not all(is_finite_number(v) for v in trange):
        raise ValueError("non-finite threshold_range value")
    lo = float(trange[0])
    hi = float(trange[1])
    if lo > hi:
        raise ValueError("threshold_range lo > hi")

    return edges_arr, counts_list, valid_list, total_list, float(cutoff), lo, hi


def eta_per_split(counts, centers):
    """Return (defined mask, eta values) for every split s = 0 .. B-2.

    The whole histogram is undefined (all splits undefined) if its total
    count is zero or fewer than two bins have a positive count. A split is
    undefined if either class has total count zero.
    """
    n_splits = counts.size - 1
    defined = np.zeros(max(n_splits, 0), dtype=bool)
    eta = np.zeros(max(n_splits, 0), dtype=float)
    if n_splits < 1:
        return defined, eta
    total = float(counts.sum())
    if total <= 0.0 or int(np.count_nonzero(counts > 0.0)) < 2:
        return defined, eta
    cx = counts * centers
    cx_total = float(cx.sum())
    mean_total = cx_total / total
    var_total = float((counts * (centers - mean_total) ** 2).sum()) / total
    if not (var_total > 0.0):
        return defined, eta
    c0 = np.cumsum(counts)[:n_splits]
    cx0 = np.cumsum(cx)[:n_splits]
    c1 = total - c0
    cx1 = cx_total - cx0
    ok = (c0 > 0.0) & (c1 > 0.0)
    if np.any(ok):
        m0 = cx0[ok] / c0[ok]
        m1 = cx1[ok] / c1[ok]
        eta[ok] = (c0[ok] / total) * (c1[ok] / total) * (m0 - m1) ** 2 / var_total
        defined[ok] = True
    return defined, eta


def no_bimodal(tile_bmax):
    return {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": [None if v is None else float(v) for v in tile_bmax],
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result(invalid_result())
        return 0

    try:
        edges, counts_list, valid_list, total_list, cutoff, lo, hi = parse_input(data)
    except Exception:
        write_result(invalid_result())
        return 0

    n_bins = edges.size - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    if n_bins >= 2:
        in_range = (edges[1:n_bins] >= lo) & (edges[1:n_bins] <= hi)
    else:
        in_range = np.zeros(0, dtype=bool)

    tile_bmax = []
    selected = []
    selected_counts = []
    for idx in range(len(counts_list)):
        counts = counts_list[idx]
        # Eligibility: at least half of the tile pixels are valid.
        if 2 * valid_list[idx] < total_list[idx]:
            tile_bmax.append(None)
            continue
        defined, eta = eta_per_split(counts, centers)
        usable = defined & in_range
        if not np.any(usable):
            tile_bmax.append(None)
            continue
        bmax = float(eta[usable].max())
        tile_bmax.append(bmax)
        if bmax > cutoff:
            selected.append(idx)
            selected_counts.append(counts)

    if len(selected) == 0:
        write_result(no_bimodal(tile_bmax))
        return 0

    # Pool the counts of all selected tiles bin by bin.
    pooled = np.zeros(n_bins, dtype=float)
    for counts in selected_counts:
        pooled = pooled + counts

    defined, eta = eta_per_split(pooled, centers)
    usable = defined & in_range
    if not np.any(usable):
        # Cannot occur once a tile is selected; degrade gracefully anyway.
        write_result(no_bimodal(tile_bmax))
        return 0

    eta_max = float(eta[usable].max())
    best = usable & (eta >= eta_max - SPLIT_TOL)
    split = int(np.argmax(best))  # smallest s attaining the maximum

    write_result({
        "status": "OK",
        "tile_bmax": [None if v is None else float(v) for v in tile_bmax],
        "selected_tiles": [int(i) for i in selected],
        "split_index": split,
        "threshold": float(edges[split + 1]),
        "criterion": float(eta[split]),
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
