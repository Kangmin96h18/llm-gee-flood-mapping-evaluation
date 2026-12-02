import json
import math
from pathlib import Path


def is_valid_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_valid_optional_number(val):
    return val is None or is_valid_number(val)


def invalid_input_result():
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
        return invalid_input_result()

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return invalid_input_result()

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
        return invalid_input_result()

    N = len(pre_db)
    if N < 1 or len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
        return invalid_input_result()

    if not is_valid_number(k) or k < 0:
        return invalid_input_result()

    for i in range(N):
        if not is_valid_optional_number(pre_db[i]):
            return invalid_input_result()
        if not is_valid_optional_number(post_db[i]):
            return invalid_input_result()
        if not isinstance(jrc_known[i], bool):
            return invalid_input_result()
        if not isinstance(permanent[i], bool):
            return invalid_input_result()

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
    threshold_val = mean_val - float(k) * std_val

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
        result = invalid_input_result()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
