import json
import math
from pathlib import Path


OUTPUT_KEYS = ("status", "n", "mean", "std", "threshold", "flood")


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_boolean(value):
    return isinstance(value, bool)


def is_valid_observation(value):
    if value is None:
        return True
    if not is_number(value):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    required = ("pre_db", "post_db", "jrc_known", "permanent", "k")
    if any(key not in data for key in required):
        return invalid_result()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(seq, list) for seq in (pre_db, post_db, jrc_known, permanent)):
        return invalid_result()

    n_pixels = len(pre_db)
    if not (len(post_db) == len(jrc_known) == len(permanent) == n_pixels):
        return invalid_result()

    if not is_number(k):
        return invalid_result()
    try:
        k_float = float(k)
    except (OverflowError, ValueError):
        return invalid_result()
    if not math.isfinite(k_float) or k_float < 0.0:
        return invalid_result()

    for value in pre_db:
        if not is_valid_observation(value):
            return invalid_result()
    for value in post_db:
        if not is_valid_observation(value):
            return invalid_result()
    for value in jrc_known:
        if not is_boolean(value):
            return invalid_result()
    for value in permanent:
        if not is_boolean(value):
            return invalid_result()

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
            "flood": [None] * n_pixels,
        }

    mean = math.fsum(diffs) / n
    variance = math.fsum((d - mean) ** 2 for d in diffs) / n
    if variance < 0.0:
        variance = 0.0
    std = math.sqrt(variance)
    threshold = mean - k_float * std

    flood = []
    for pre, post, known, is_perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not known:
            flood.append(None)
        elif is_perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            flood.append(1 if d < threshold else 0)

    return {
        "status": "OK",
        "n": int(n),
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
        "flood": flood,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except Exception:
        result = invalid_result()

    # Ensure only the contracted fields are emitted and all values are JSON-safe.
    result = {key: result.get(key) for key in OUTPUT_KEYS}
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
