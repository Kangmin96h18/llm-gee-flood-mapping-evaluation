import json
import math
from pathlib import Path
import numpy as np

def invalid_input():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None
    }

def is_real_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))

def solve(data):
    if not isinstance(data, dict):
        return invalid_input()
    
    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return invalid_input()
    
    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return invalid_input()
    
    N = len(pre_db)
    if N < 1 or any(len(lst) != N for lst in (post_db, jrc_known, permanent)):
        return invalid_input()

    if not is_real_number(k) or float(k) < 0.0:
        return invalid_input()
    k_val = float(k)

    for i in range(N):
        if not isinstance(jrc_known[i], bool) or not isinstance(permanent[i], bool):
            return invalid_input()
        if pre_db[i] is not None and not is_real_number(pre_db[i]):
            return invalid_input()
        if post_db[i] is not None and not is_real_number(post_db[i]):
            return invalid_input()

    diffs = []
    for i in range(N):
        if pre_db[i] is not None and post_db[i] is not None:
            diffs.append(float(post_db[i]) - float(pre_db[i]))

    n = len(diffs)
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N
        }

    diffs_arr = np.array(diffs, dtype=np.float64)
    mean_val = float(np.mean(diffs_arr))
    std_val = float(np.std(diffs_arr, ddof=0))
    threshold_val = float(mean_val - k_val * std_val)

    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or not jrc_known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            d = float(post_db[i]) - float(pre_db[i])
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
        "flood": flood
    }

def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        result = solve(data)
    except Exception:
        result = invalid_input()
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")

if __name__ == "__main__":
    main()
