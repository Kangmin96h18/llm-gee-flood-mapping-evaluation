#!/usr/bin/env python3
import json
import math

INPUT_FILE = "input.json"
OUTPUT_FILE = "result.json"


class InvalidInput(Exception):
    pass


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def write_result(result):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


def finite_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInput
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise InvalidInput
    if not math.isfinite(value):
        raise InvalidInput
    return value


def build_result(data):
    if not isinstance(data, dict):
        raise InvalidInput

    try:
        pre = data["pre_db"]
        post = data["post_db"]
        jrc_known = data["jrc_known"]
        permanent = data["permanent"]
        k_raw = data["k"]
    except (KeyError, TypeError):
        raise InvalidInput

    if not all(
        isinstance(x, list) for x in (pre, post, jrc_known, permanent)
    ):
        raise InvalidInput

    n_pixels = len(pre)
    if (
        n_pixels < 1
        or len(post) != n_pixels
        or len(jrc_known) != n_pixels
        or len(permanent) != n_pixels
    ):
        raise InvalidInput

    k = finite_float(k_raw)
    if k < 0:
        raise InvalidInput

    for i in range(n_pixels):
        if type(jrc_known[i]) is not bool or type(permanent[i]) is not bool:
            raise InvalidInput

    pre_vals = [None] * n_pixels
    post_vals = [None] * n_pixels

    for i in range(n_pixels):
        a = pre[i]
        b = post[i]

        if a is not None:
            a = finite_float(a)
        if b is not None:
            b = finite_float(b)

        pre_vals[i] = a
        post_vals[i] = b

    diffs = []
    for a, b in zip(pre_vals, post_vals):
        if a is not None and b is not None:
            d = b - a
            if not math.isfinite(d):
                raise InvalidInput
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

    mean = math.fsum(diffs) / n
    variance = math.fsum((d - mean) * (d - mean) for d in diffs) / n
    if variance < 0.0:
        variance = 0.0
    std = math.sqrt(variance)
    threshold = mean - k * std

    if not (
        math.isfinite(mean)
        and math.isfinite(std)
        and math.isfinite(threshold)
    ):
        raise InvalidInput

    flood = []
    for i in range(n_pixels):
        a = pre_vals[i]
        b = post_vals[i]

        if a is None or b is None or not jrc_known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            flood.append(1 if (b - a) < threshold else 0)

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
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        result = build_result(data)
    except InvalidInput:
        result = invalid_result()
    except Exception:
        result = invalid_result()

    write_result(result)


if __name__ == "__main__":
    main()
