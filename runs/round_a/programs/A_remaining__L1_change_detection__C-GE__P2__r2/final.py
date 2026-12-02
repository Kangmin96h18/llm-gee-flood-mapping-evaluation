import json
import math
from pathlib import Path
import numpy as np


def is_valid_number(val):
    """Check if value is a finite int or float (excluding bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val)


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def solve():
    input_path = Path("input.json")
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception:
        return invalid_result()

    if not isinstance(data, dict):
        return invalid_result()

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return invalid_result()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    # Validate k
    if not is_valid_number(k) or k < 0:
        return invalid_result()
    k = float(k)

    # Validate lists and lengths
    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return invalid_result()

    N = len(pre_db)
    if N < 1 or any(len(lst) != N for lst in (post_db, jrc_known, permanent)):
        return invalid_result()

    # Validate list elements and collect valid differences
    diffs = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        kn = jrc_known[i]
        perm = permanent[i]

        if not isinstance(kn, bool) or not isinstance(perm, bool):
            return invalid_result()

        if pre is not None and not is_valid_number(pre):
            return invalid_result()
        if post is not None and not is_valid_number(post):
            return invalid_result()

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

    diffs_arr = np.array(diffs, dtype=np.float64)
    mean_val = float(np.mean(diffs_arr))
    std_val = float(np.std(diffs_arr, ddof=0))
    threshold_val = float(mean_val - k * std_val)

    flood = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        kn = jrc_known[i]
        perm = permanent[i]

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
        "mean": mean_val,
        "std": std_val,
        "threshold": threshold_val,
        "flood": flood,
    }


if __name__ == "__main__":
    result = solve()
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )
