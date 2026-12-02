import json
import math
from pathlib import Path

import numpy as np

FIELDS = ("pre_db", "post_db", "jrc_known", "permanent", "k")


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_finite_number(value):
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def validate(data):
    if not isinstance(data, dict):
        return None

    if any(field not in data for field in FIELDS):
        return None

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not isinstance(pre_db, list):
        return None
    if not isinstance(post_db, list):
        return None
    if not isinstance(jrc_known, list):
        return None
    if not isinstance(permanent, list):
        return None

    n_pixels = len(pre_db)
    if len(post_db) != n_pixels or len(jrc_known) != n_pixels or len(permanent) != n_pixels:
        return None

    if not is_finite_number(k) or float(k) < 0.0:
        return None

    for value in pre_db:
        if value is not None and not is_finite_number(value):
            return None
    for value in post_db:
        if value is not None and not is_finite_number(value):
            return None

    for value in jrc_known:
        if not isinstance(value, bool):
            return None
    for value in permanent:
        if not isinstance(value, bool):
            return None

    return {
        "pre_db": pre_db,
        "post_db": post_db,
        "jrc_known": jrc_known,
        "permanent": permanent,
        "k": float(k),
        "n_pixels": n_pixels,
    }


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        write_result(invalid_result())
        return

    valid = validate(data)
    if valid is None:
        write_result(invalid_result())
        return

    pre_db = valid["pre_db"]
    post_db = valid["post_db"]
    jrc_known = valid["jrc_known"]
    permanent = valid["permanent"]
    k = valid["k"]
    n_pixels = valid["n_pixels"]

    differences = []
    valid_indices = []

    for i in range(n_pixels):
        pre = pre_db[i]
        post = post_db[i]
        if pre is not None and post is not None:
            differences.append(float(post) - float(pre))
            valid_indices.append(i)

    n = len(differences)

    if n == 0:
        result = {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_pixels,
        }
        write_result(result)
        return

    diffs = np.asarray(differences, dtype=np.float64)
    mean = float(np.mean(diffs))
    std = float(np.std(diffs, ddof=0))
    threshold = float(mean - k * std)

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        write_result(invalid_result())
        return

    flood = []
    for i in range(n_pixels):
        pre = pre_db[i]
        post = post_db[i]

        if pre is None or post is None or not jrc_known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            flood.append(1 if d < threshold else 0)

    result = {
        "status": "OK",
        "n": int(n),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }

    write_result(result)


if __name__ == "__main__":
    main()
