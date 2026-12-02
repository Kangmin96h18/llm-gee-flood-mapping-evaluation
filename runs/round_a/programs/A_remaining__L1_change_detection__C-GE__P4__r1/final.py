import json
import math
from pathlib import Path


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_valid_number(val):
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def main():
    input_path = Path("input.json")
    output_path = Path("result.json")

    try:
        raw_text = input_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception:
        output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
        return

    if not isinstance(data, dict):
        output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
        return

    required_keys = ("pre_db", "post_db", "jrc_known", "permanent", "k")
    if any(k not in data for k in required_keys):
        output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
        return

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
        return

    N = len(pre_db)
    if N < 1 or any(len(lst) != N for lst in (post_db, jrc_known, permanent)):
        output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
        return

    if not is_valid_number(k) or k < 0:
        output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
        return

    for x in pre_db:
        if x is not None and not is_valid_number(x):
            output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
            return

    for x in post_db:
        if x is not None and not is_valid_number(x):
            output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
            return

    for b in jrc_known:
        if not isinstance(b, bool):
            output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
            return

    for b in permanent:
        if not isinstance(b, bool):
            output_path.write_text(json.dumps(invalid_result()), encoding="utf-8")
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
        output_path.write_text(json.dumps(result), encoding="utf-8")
        return

    mean = math.fsum(diffs) / n
    variance = math.fsum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(variance)
    threshold = mean - float(k) * std

    flood = []
    for pre, post, known, perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not known:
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
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
        "flood": flood,
    }
    output_path.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
