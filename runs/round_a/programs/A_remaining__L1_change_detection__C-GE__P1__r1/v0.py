import json
import math
import numpy as np


def is_valid_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def write_invalid_input():
    result = {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_invalid_input()
        return

    if not isinstance(data, dict):
        write_invalid_input()
        return

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        write_invalid_input()
        return

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not (
        isinstance(pre_db, list)
        and isinstance(post_db, list)
        and isinstance(jrc_known, list)
        and isinstance(permanent, list)
    ):
        write_invalid_input()
        return

    N = len(pre_db)
    if N < 1 or len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
        write_invalid_input()
        return

    if not is_valid_number(k) or k < 0:
        write_invalid_input()
        return

    # Validate array elements
    for i in range(N):
        if pre_db[i] is not None and not is_valid_number(pre_db[i]):
            write_invalid_input()
            return
        if post_db[i] is not None and not is_valid_number(post_db[i]):
            write_invalid_input()
            return
        if not isinstance(jrc_known[i], bool):
            write_invalid_input()
            return
        if not isinstance(permanent[i], bool):
            write_invalid_input()
            return

    diffs = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and post is not None:
            diffs.append(float(post) - float(pre))

    n = len(diffs)
    if n == 0:
        result = {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N,
        }
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f)
        return

    diffs_arr = np.array(diffs, dtype=np.float64)
    mean_val = float(np.mean(diffs_arr))
    std_val = float(np.std(diffs_arr, ddof=0))
    threshold_val = float(mean_val - float(k) * std_val)

    flood = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        known = jrc_known[i]
        perm = permanent[i]

        if pre is None or post is None or not known:
            flood.append(None)
        elif perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            if d < threshold_val:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        "status": "OK",
        "n": int(n),
        "mean": mean_val,
        "std": std_val,
        "threshold": threshold_val,
        "flood": flood,
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
