import json
import math
import numpy as np


def is_finite_number(x):
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_result(), f)
        return

    if not isinstance(data, dict):
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_result(), f)
        return

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_result(), f)
        return

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not is_finite_number(k) or k < 0:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_result(), f)
        return

    if not (
        isinstance(pre_db, list)
        and isinstance(post_db, list)
        and isinstance(jrc_known, list)
        and isinstance(permanent, list)
    ):
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_result(), f)
        return

    N = len(pre_db)
    if N < 1 or len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(invalid_result(), f)
        return

    diffs = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        jk = jrc_known[i]
        perm = permanent[i]

        if pre is not None and not is_finite_number(pre):
            with open("result.json", "w", encoding="utf-8") as f:
                json.dump(invalid_result(), f)
            return
        if post is not None and not is_finite_number(post):
            with open("result.json", "w", encoding="utf-8") as f:
                json.dump(invalid_result(), f)
            return
        if not isinstance(jk, bool) or not isinstance(perm, bool):
            with open("result.json", "w", encoding="utf-8") as f:
                json.dump(invalid_result(), f)
            return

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

    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    threshold = float(mean - float(k) * std)

    flood = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        jk = jrc_known[i]
        perm = permanent[i]

        if pre is None or post is None or not jk:
            flood.append(None)
        elif perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            if d < threshold:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        "status": "OK",
        "n": int(n),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
