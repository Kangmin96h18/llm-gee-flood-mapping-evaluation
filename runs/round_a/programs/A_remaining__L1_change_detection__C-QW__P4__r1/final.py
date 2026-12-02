#!/usr/bin/env python3
"""
Task L1: change detection with a mean-minus-k-standard-deviation threshold.

Reads  : input.json  (current working directory)
Writes : result.json (current working directory)

Rules implemented
-----------------
* Statistics domain : every pixel with pre_db and post_db both not null
                      (independent of jrc_known / permanent).
* D                 : post_db - pre_db  (dB difference, post minus pre)
* mu, sigma         : mean and POPULATION standard deviation (ddof = 0) of D
* T                 : mu - k * sigma
* Classification (input order):
      null  if pre_db or post_db is null, or jrc_known is false
      0     if permanent is true
      1     if D < T   (strictly less; equality is not flood)
      0     otherwise
* n == 0            -> status "NO_VALID_PIXELS", n = 0, mean/std/threshold null,
                       flood = N nulls
* invalid payload   -> status "INVALID_INPUT", every other field null
Only the standard library and NumPy are used. No network / GEE access.
"""

import json
import math
import os
import sys

import numpy as np

OUT_NAME = "result.json"


# --------------------------------------------------------------------------
# output helpers
# --------------------------------------------------------------------------
def _clean_float(value):
    """Return a JSON-safe float or None (never NaN / Infinity)."""
    if value is None:
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _emit(payload):
    """Write result.json (UTF-8) and return exit code 0."""
    safe = {
        "status": payload.get("status"),
        "n": payload.get("n"),
        "mean": _clean_float(payload.get("mean")),
        "std": _clean_float(payload.get("std")),
        "threshold": _clean_float(payload.get("threshold")),
        "flood": payload.get("flood"),
    }
    text = json.dumps(safe, ensure_ascii=False, allow_nan=False)
    with open(os.path.join(os.getcwd(), OUT_NAME), "w", encoding="utf-8") as fh:
        fh.write(text)
    return 0


def _invalid():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


# --------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------
def _is_real_number(value):
    """True for finite int/float, excluding bool (bool is a subclass of int)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


# --------------------------------------------------------------------------
# core computation
# --------------------------------------------------------------------------
def compute(data):
    if not isinstance(data, dict):
        return _invalid()

    for key in ("pre_db", "post_db", "jrc_known", "permanent", "k"):
        if key not in data:
            return _invalid()

    pre = data["pre_db"]
    post = data["post_db"]
    jrc = data["jrc_known"]
    perm = data["permanent"]
    k = data["k"]

    for lst in (pre, post, jrc, perm):
        if not isinstance(lst, list):
            return _invalid()

    n_pix = len(pre)
    if len(post) != n_pix or len(jrc) != n_pix or len(perm) != n_pix:
        return _invalid()          # lists of different lengths

    if not _is_real_number(k) or float(k) < 0.0:
        return _invalid()          # k must be a finite number >= 0
    k = float(k)

    for value in pre:
        if value is not None and not _is_real_number(value):
            return _invalid()
    for value in post:
        if value is not None and not _is_real_number(value):
            return _invalid()
    for value in jrc:
        if not isinstance(value, bool):
            return _invalid()      # non-boolean mask value
    for value in perm:
        if not isinstance(value, bool):
            return _invalid()      # non-boolean mask value

    pre_f = [None if v is None else float(v) for v in pre]
    post_f = [None if v is None else float(v) for v in post]

    # ---- statistics domain: both observations present --------------------
    idx = [i for i in range(n_pix) if pre_f[i] is not None and post_f[i] is not None]
    n = len(idx)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_pix,
        }

    diffs = np.array([post_f[i] - pre_f[i] for i in idx], dtype=np.float64)
    mu = float(np.mean(diffs))
    sigma = float(np.std(diffs, ddof=0))     # population standard deviation
    threshold = mu - k * sigma

    if not (math.isfinite(mu) and math.isfinite(sigma) and math.isfinite(threshold)):
        return _invalid()

    # ---- classification in input order -----------------------------------
    flood = []
    for i in range(n_pix):
        p = pre_f[i]
        q = post_f[i]
        if p is None or q is None or not jrc[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(int(0))
        elif (q - p) < threshold:
            flood.append(int(1))
        else:
            flood.append(int(0))

    return {
        "status": "OK",
        "n": int(n),
        "mean": mu,
        "std": sigma,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    try:
        with open(os.path.join(os.getcwd(), "input.json"), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return _emit(_invalid())

    try:
        result = compute(data)
    except Exception:
        result = _invalid()

    if not isinstance(result, dict):
        result = _invalid()

    return _emit(result)


if __name__ == "__main__":
    sys.exit(main())
