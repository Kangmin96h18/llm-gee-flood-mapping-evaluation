import json
import math
import numpy as np


def write_result(status, n, mean, std, threshold, flood):
    result = {
        "status": status,
        "n": n,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


def is_valid_number(val):
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result("INVALID_INPUT", None, None, None, None, None)
        return

    if not isinstance(data, dict):
        write_result("INVALID_INPUT", None, None, None, None, None)
        return

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        write_result("INVALID_INPUT", None, None, None, None, None)
        return

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        write_result("INVALID_INPUT", None, None, None, None, None)
        return

    N = len(pre_db)
    if N < 1 or any(len(lst) != N for lst in (post_db, jrc_known, permanent)):
        write_result("INVALID_INPUT", None, None, None, None, None)
        return

    if not is_valid_number(k) or k < 0:
        write_result("INVALID_INPUT", None, None, None, None, None)
        return
    k = float(k)

    for i in range(N):
        if not isinstance(jrc_known[i], bool) or not isinstance(permanent[i], bool):
            write_result("INVALID_INPUT", None, None, None, None, None)
            return
        if pre_db[i] is not None and not is_valid_number(pre_db[i]):
            write_result("INVALID_INPUT", None, None, None, None, None)
            return
        if post_db[i] is not None and not is_valid_number(post_db[i]):
            write_result("INVALID_INPUT", None, None, None, None, None)
            return

    diffs = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and post is not None:
            diffs.append(float(post) - float(pre))

    n = int(len(diffs))
    if n == 0:
        write_result("NO_VALID_PIXELS", 0, None, None, None, [None] * N)
        return

    diffs_arr = np.array(diffs, dtype=np.float64)
    mean_val = float(np.mean(diffs_arr))
    std_val = float(np.std(diffs_arr, ddof=0))
    threshold_val = float(mean_val - k * std_val)

    flood = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        if pre is None or post is None or not jrc_known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            if d < threshold_val:
                flood.append(1)
            else:
                flood.append(0)

    write_result("OK", n, mean_val, std_val, threshold_val, flood)


if __name__ == "__main__":
    main()
