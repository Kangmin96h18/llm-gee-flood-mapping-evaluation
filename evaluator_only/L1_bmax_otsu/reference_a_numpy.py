"""Reference A (NumPy, direct class statistics). Valid solution.py for L1_bmax_otsu.

Kept outside every model-visible directory. Used as a positive control and to compute
expected values for the hidden fixtures (cross-checked by reference B).
"""

import json
import math
from pathlib import Path

import numpy as np

TIE = 1e-12
FIELDS = ("status", "tile_bmax", "selected_tiles", "split_index", "threshold", "criterion")


def fail(status, tile_bmax=None, selected=None):
    return {"status": status, "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": None, "threshold": None, "criterion": None}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def valid_input(data):
    if not isinstance(data, dict):
        return False
    edges, tiles = data.get("bin_edges"), data.get("tiles")
    cutoff, rng = data.get("bmax_cutoff"), data.get("threshold_range")
    if not isinstance(edges, list) or len(edges) < 2 or not all(map(_num, edges)):
        return False
    if any(b <= a for a, b in zip(edges, edges[1:])):
        return False
    if not _num(cutoff) or not 0 < cutoff < 1:
        return False
    if not isinstance(rng, list) or len(rng) != 2 or not all(map(_num, rng)) or rng[0] > rng[1]:
        return False
    if not isinstance(tiles, list) or not tiles:
        return False
    for t in tiles:
        if not isinstance(t, dict):
            return False
        c, v, n = t.get("counts"), t.get("valid_pixels"), t.get("tile_pixels")
        if not isinstance(c, list) or len(c) != len(edges) - 1 or not all(map(_num, c)) or min(c) < 0:
            return False
        if not (_int(v) and _int(n) and n > 0 and 0 <= v <= n):
            return False
    return True


def eta_curve(e, c, candidates):
    """Normalised between-class variance for each candidate split (None where undefined)."""
    x = (e[:-1] + e[1:]) / 2
    total = c.sum()
    if total <= 0 or np.count_nonzero(c > 0) < 2:
        return None  # total variance is exactly zero or undefined
    mean = (c * x).sum() / total
    var_t = (c * (x - mean) ** 2).sum() / total
    out = {}
    for s in candidates:
        n0 = c[: s + 1].sum()
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = (c[: s + 1] * x[: s + 1]).sum() / n0
        m1 = (c[s + 1:] * x[s + 1:]).sum() / n1
        out[s] = float((n0 / total) * (n1 / total) * (m0 - m1) ** 2 / var_t)
    return out


def bmax_otsu(data):
    e = np.asarray(data["bin_edges"], dtype=float)
    lo, hi = data["threshold_range"]
    candidates = [s for s in range(len(e) - 2) if lo <= e[s + 1] <= hi]
    tile_bmax = []
    for t in data["tiles"]:
        if 2 * t["valid_pixels"] < t["tile_pixels"]:
            tile_bmax.append(None)
            continue
        curve = eta_curve(e, np.asarray(t["counts"], dtype=float), candidates)
        tile_bmax.append(max(curve.values()) if curve else None)
    selected = [i for i, b in enumerate(tile_bmax) if b is not None and b > data["bmax_cutoff"]]
    if not selected:
        return fail("NO_BIMODAL_TILE", tile_bmax, [])
    pooled = np.sum([np.asarray(data["tiles"][i]["counts"], dtype=float) for i in selected], axis=0)
    curve = eta_curve(e, pooled, candidates)
    best = max(curve.values())
    s = min(k for k, v in curve.items() if v >= best - TIE)
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": s, "threshold": float(e[s + 1]), "criterion": curve[s]}


def solve(data):
    if not valid_input(data):
        return fail("INVALID_INPUT")
    return bmax_otsu(data)


if __name__ == "__main__":
    try:
        payload = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    Path("result.json").write_text(json.dumps(solve(payload), allow_nan=False), encoding="utf-8")
