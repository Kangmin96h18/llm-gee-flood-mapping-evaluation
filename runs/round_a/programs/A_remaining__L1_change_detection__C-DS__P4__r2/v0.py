import json
import math


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_finite_real(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x))
    except (OverflowError, ValueError):
        return False


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    try:
        pre_db = data["pre_db"]
        post_db = data["post_db"]
        jrc_known = data["jrc_known"]
        permanent = data["permanent"]
        k_value = data["k"]
    except (KeyError, TypeError):
        return invalid_result()

    if not isinstance(pre_db, list):
        return invalid_result()
    if not isinstance(post_db, list):
        return invalid_result()
    if not isinstance(jrc_known, list):
        return invalid_result()
    if not isinstance(permanent, list):
        return invalid_result()

    n_pixels = len(pre_db)
    if (len(post_db) != n_pixels or
            len(jrc_known) != n_pixels or
            len(permanent) != n_pixels):
        return invalid_result()

    if not is_finite_real(k_value):
        return invalid_result()
    k = float(k_value)
    if k < 0.0:
        return invalid_result()

    for i in range(n_pixels):
        pre = pre_db[i]
        post = post_db[i]
        if pre is not None and not is_finite_real(pre):
            return invalid_result()
        if post is not None and not is_finite_real(post):
            return invalid_result()
        if not isinstance(jrc_known[i], bool):
            return invalid_result()
        if not isinstance(permanent[i], bool):
            return invalid_result()

    diffs = []
    for i in range(n_pixels):
        pre = pre_db[i]
        post = post_db[i]
        if pre is not None and post is not None:
            d = float(post) - float(pre)
            if not math.isfinite(d):
                return invalid_result()
            diffs.append(d)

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

    try:
        mean = math.fsum(diffs) / n
        variance = math.fsum((d - mean) * (d - mean) for d in diffs) / n
        std = math.sqrt(variance)
        threshold = mean - k * std
    except (OverflowError, ValueError, ZeroDivisionError):
        return invalid_result()

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        return invalid_result()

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
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        result = solve(data)
    except Exception:
        result = invalid_result()

    try:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
    except Exception:
        fallback = invalid_result()
        try:
            with open("result.json", "w", encoding="utf-8") as f:
                json.dump(fallback, f, ensure_ascii=False, allow_nan=False)
        except Exception:
            pass


if __name__ == "__main__":
    main()
