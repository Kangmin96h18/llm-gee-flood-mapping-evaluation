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


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    fields = ("pre_db", "post_db", "jrc_known", "permanent")
    if any(not isinstance(data.get(name), list) for name in fields):
        return invalid_result()

    pre, post, known, permanent = (data[name] for name in fields)
    size = len(pre)
    if size == 0 or any(len(values) != size for values in (post, known, permanent)):
        return invalid_result()

    k = data.get("k")
    if (
        isinstance(k, bool)
        or not isinstance(k, (int, float))
        or not math.isfinite(k)
        or k < 0
    ):
        return invalid_result()

    if any(type(value) is not bool for value in known + permanent):
        return invalid_result()

    for values in (pre, post):
        for value in values:
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return invalid_result()

    differences = [
        None if before is None or after is None else after - before
        for before, after in zip(pre, post)
    ]
    valid = [difference for difference in differences if difference is not None]
    n = len(valid)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * size,
        }

    mean = math.fsum(valid) / n
    std = math.sqrt(math.fsum((value - mean) ** 2 for value in valid) / n)
    threshold = mean - k * std

    flood = []
    for difference, is_known, is_permanent in zip(differences, known, permanent):
        if difference is None or not is_known:
            flood.append(None)
        elif is_permanent:
            flood.append(0)
        else:
            flood.append(1 if difference < threshold else 0)

    return {
        "status": "OK",
        "n": n,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        result = invalid_result()
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
