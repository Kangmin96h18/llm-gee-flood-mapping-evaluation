import json
import math


def main():
    with open("input.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    invalid = {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }

    def write_result(result):
        with open("result.json", "w", encoding="utf-8") as file:
            json.dump(result, file, allow_nan=False)

    fields = ("pre_db", "post_db", "jrc_known", "permanent")
    if not isinstance(data, dict) or any(
        not isinstance(data.get(field), list) for field in fields
    ):
        write_result(invalid)
        return

    pre = data["pre_db"]
    post = data["post_db"]
    known = data["jrc_known"]
    permanent = data["permanent"]
    k = data.get("k")
    size = len(pre)

    if (
        size == 0
        or any(len(data[field]) != size for field in fields)
        or type(k) not in (int, float)
        or not math.isfinite(k)
        or k < 0
        or any(type(value) is not bool for value in known)
        or any(type(value) is not bool for value in permanent)
        or any(
            value is not None
            and (type(value) not in (int, float) or not math.isfinite(value))
            for values in (pre, post)
            for value in values
        )
    ):
        write_result(invalid)
        return

    differences = [
        None if before is None or after is None else after - before
        for before, after in zip(pre, post)
    ]
    valid_differences = [value for value in differences if value is not None]
    n = len(valid_differences)

    if n == 0:
        write_result({
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * size,
        })
        return

    mean = math.fsum(valid_differences) / n
    variance = math.fsum((value - mean) ** 2 for value in valid_differences) / n
    std = math.sqrt(variance)
    threshold = mean - k * std

    flood = []
    for difference, is_known, is_permanent in zip(differences, known, permanent):
        if difference is None or not is_known:
            flood.append(None)
        elif is_permanent:
            flood.append(0)
        else:
            flood.append(1 if difference < threshold else 0)

    write_result({
        "status": "OK",
        "n": n,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    })


if __name__ == "__main__":
    main()
