import json
import math
from pathlib import Path


def is_finite_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val)


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def invalid_input_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        write_result(invalid_input_result())
        return

    if not isinstance(data, dict):
        write_result(invalid_input_result())
        return

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        write_result(invalid_input_result())
        return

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
        write_result(invalid_input_result())
        return

    N = len(pre_db)
    if N < 1 or len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
        write_result(invalid_input_result())
        return

    if not is_finite_number(k) or k < 0:
        write_result(invalid_input_result())
        return
    k = float(k)

    for i in range(N):
        if pre_db[i] is not None and not is_finite_number(pre_db[i]):
            write_result(invalid_input_result())
            return
        if post_db[i] is not None and not is_finite_number(post_db[i]):
            write_result(invalid_input_result())
            return
        if not isinstance(jrc_known[i], bool) or not isinstance(permanent[i], bool):
            write_result(invalid_input_result())
            return

    diffs = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and post is not None:
            diffs.append(float(post) - float(pre))

    n = len(diffs)
    if n == 0:
        write_result(
            {
                "status": "NO_VALID_PIXELS",
                "n": 0,
                "mean": None,
                "std": None,
                "threshold": None,
                "flood": [None] * N,
            }
        )
        return

    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / n
    std = math.sqrt(variance)
    threshold = mean - k * std

    flood = []
    for i in range(N):
        pre = pre_db[i]
        post = post_db[i]
        if pre is None or post is None or not jrc_known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            flood.append(1 if d < threshold else 0)

    write_result(
        {
            "status": "OK",
            "n": int(n),
            "mean": float(mean),
            "std": float(std),
            "threshold": float(threshold),
            "flood": flood,
        }
    )


if __name__ == "__main__":
    main()
