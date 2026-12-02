import json
import math
import os
import sys


OUT_NAME = "result.json"


def make_invalid():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def write_result(obj):
    with open(OUT_NAME, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def is_number(v):
    """True for real finite numbers, excluding booleans."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        try:
            return math.isfinite(float(v))
        except (OverflowError, ValueError, TypeError):
            return False
    return False


def is_bool(v):
    return isinstance(v, bool)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result(make_invalid())
        return 0

    if not isinstance(data, dict):
        write_result(make_invalid())
        return 0

    for key in ("pre_db", "post_db", "jrc_known", "permanent", "k"):
        if key not in data:
            write_result(make_invalid())
            return 0

    pre = data["pre_db"]
    post = data["post_db"]
    known = data["jrc_known"]
    perm = data["permanent"]
    k = data["k"]

    if not isinstance(pre, list) or not isinstance(post, list) or \
       not isinstance(known, list) or not isinstance(perm, list):
        write_result(make_invalid())
        return 0

    n_total = len(pre)
    if len(post) != n_total or len(known) != n_total or len(perm) != n_total:
        write_result(make_invalid())
        return 0

    # Validate k: finite real number, k >= 0, not a boolean.
    if isinstance(k, bool) or not isinstance(k, (int, float)):
        write_result(make_invalid())
        return 0
    try:
        kf = float(k)
    except (OverflowError, ValueError, TypeError):
        write_result(make_invalid())
        return 0
    if not math.isfinite(kf) or kf < 0:
        write_result(make_invalid())
        return 0

    # Validate element types.
    for i in range(n_total):
        p = pre[i]
        q = post[i]
        if p is not None and not is_number(p):
            write_result(make_invalid())
            return 0
        if q is not None and not is_number(q):
            write_result(make_invalid())
            return 0
        if not is_bool(known[i]):
            write_result(make_invalid())
            return 0
        if not is_bool(perm[i]):
            write_result(make_invalid())
            return 0

    # Statistics domain: both observations present (regardless of masks).
    diffs = []
    for i in range(n_total):
        p = pre[i]
        q = post[i]
        if p is not None and q is not None:
            diffs.append(float(q) - float(p))

    n = len(diffs)

    if n == 0:
        write_result({
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_total,
        })
        return 0

    mean = math.fsum(diffs) / n
    sq = math.fsum((d - mean) * (d - mean) for d in diffs) / n
    if sq < 0.0:
        sq = 0.0
    std = math.sqrt(sq)
    threshold = mean - kf * std

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        # Extremely unlikely with finite inputs, but never emit NaN/Infinity.
        write_result(make_invalid())
        return 0

    flood = []
    for i in range(n_total):
        p = pre[i]
        q = post[i]
        if p is None or q is None or not known[i]:
            flood.append(None)
            continue
        if perm[i]:
            flood.append(0)
            continue
        d = float(q) - float(p)
        flood.append(1 if d < threshold else 0)

    write_result({
        "status": "OK",
        "n": int(n),
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
        "flood": flood,
    })
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        # Never crash: emit a structured INVALID_INPUT outcome instead.
        try:
            write_result(make_invalid())
        except Exception:
            pass
        sys.exit(0)
