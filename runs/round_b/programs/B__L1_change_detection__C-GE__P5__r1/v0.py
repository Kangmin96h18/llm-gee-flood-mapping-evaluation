import json
import math
from pathlib import Path


def is_valid_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def invalid_output():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def solve(data):
    if not isinstance(data, dict):
        return invalid_output()

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return invalid_output()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return invalid_output()

    N = len(pre_db)
    if N < 1 or not (len(post_db) == len(jrc_known) == len(permanent) == N):
        return invalid_output()

    if not is_valid_number(k) or k < 0:
        return invalid_output()
    k = float(k)

    for v in pre_db:
        if v is not None and not is_valid_number(v):
            return invalid_output()
    for v in post_db:
        if v is not None and not is_valid_number(v):
            return invalid_output()
    for v in jrc_known:
        if not isinstance(v, bool):
            return invalid_output()
    for v in permanent:
        if not isinstance(v, bool):
            return invalid_output()

    diffs = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and post is not None:
            diffs.append(float(post) - float(pre))

    n = len(diffs)
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N,
        }

    mean_val = math.fsum(diffs) / n
    var_val = math.fsum((d - mean_val) ** 2 for d in diffs) / n
    std_val = math.sqrt(var_val)
    threshold_val = mean_val - k * std_val

    flood = []
    for pre, post, kn, perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not kn:
            flood.append(None)
        elif perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            if d < threshold_val:
                flood.append(1)
            else:
                flood.append(0)

    return {
        "status": "OK",
        "n": int(n),
        "mean": float(mean_val),
        "std": float(std_val),
        "threshold": float(threshold_val),
        "flood": flood,
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        result = solve(data)
    except Exception:
        result = invalid_output()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
