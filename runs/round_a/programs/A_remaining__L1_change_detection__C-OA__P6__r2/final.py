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
    if any(not isinstance(data.get(field), list) for field in fields):
        return invalid_result()

    pre, post, known, permanent = (data[field] for field in fields)
    size = len(pre)
    if size == 0 or any(len(values) != size for values in (post, known, permanent)):
        return invalid_result()

    k = data.get("k")
    if (
        type(k) not in (int, float)
        or not math.isfinite(k)
        or k < 0
        or any(type(value) is not bool for value in known)
        or any(type(value) is not bool for value in permanent)
    ):
        return invalid_result()

    for values in (pre, post):
        for value in values:
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                return invalid_result()

    differences = [
        None if before is None or after is None else after - before
        for before, after in zip(pre, post)
    ]
    samples = [value for value in differences if value is not None]
    n = len(samples)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * size,
        }

    mean = math.fsum(samples) / n
    variance = math.fsum((value - mean) ** 2 for value in samples) / n
    std = math.sqrt(variance)
    threshold = mean - k * std

    flood = []
    for difference, is_known, is_permanent in zip(differences, known, permanent):
        if difference is None or not is_known:
            flood.append(None)
        elif is_permanent:
            flood.append(0)
        else:
            flood.append(int(difference < threshold))

    return {
        "status": "OK",
        "n": n,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = solve(data)
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
