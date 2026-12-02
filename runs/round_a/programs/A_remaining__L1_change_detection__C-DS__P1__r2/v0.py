import json
import math
import numpy as np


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
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


def is_finite_number(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)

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
            raise ValueError("invalid list fields")

        n_pixels = len(pre_db)
        if (
            len(post_db) != n_pixels
            or len(jrc_known) != n_pixels
            or len(permanent) != n_pixels
        ):
            raise ValueError("inconsistent list lengths")

        if not is_finite_number(k) or float(k) < 0:
            raise ValueError("invalid k")

        k_value = float(k)

        for mask in (jrc_known, permanent):
            for value in mask:
                if not isinstance(value, bool):
                    raise ValueError("non-boolean mask value")

        differences = []

        for i in range(n_pixels):
            pre = pre_db[i]
            post = post_db[i]

            if pre is not None and not is_finite_number(pre):
                raise ValueError("invalid pre_db value")
            if post is not None and not is_finite_number(post):
                raise ValueError("invalid post_db value")

            if pre is not None and post is not None:
                differences.append(float(post) - float(pre))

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

        values = np.asarray(differences, dtype=np.float64)
        mean = float(np.mean(values, dtype=np.float64))
        std = float(np.std(values, ddof=0, dtype=np.float64))
        threshold = float(mean - k_value * std)

        if not (
            math.isfinite(mean)
            and math.isfinite(std)
            and math.isfinite(threshold)
        ):
            raise ValueError("non-finite statistics")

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

    except Exception:
        write_result(invalid_result())


if __name__ == "__main__":
    main()
