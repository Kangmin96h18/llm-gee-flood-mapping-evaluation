import json
import math
import sys

INPUT_PATH = "input.json"
RESULT_PATH = "result.json"


def write_result(result):
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


def write_invalid():
    try:
        write_result({
            "status": "INVALID_INPUT",
            "n": None,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": None,
        })
    except Exception:
        pass


def is_finite_number(x):
    # bool is a subclass of int in Python; exclude it explicitly
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_and_validate():
    """Return (pre, post, jrc, perm, k, N) if input is valid, else None."""
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        return None
    for key in ("pre_db", "post_db", "jrc_known", "permanent", "k"):
        if key not in data:
            return None

    pre = data["pre_db"]
    post = data["post_db"]
    jrc = data["jrc_known"]
    perm = data["permanent"]
    k = data["k"]

    for lst in (pre, post, jrc, perm):
        if not isinstance(lst, list):
            return None

    N = len(pre)
    if N < 1:
        return None
    if len(post) != N or len(jrc) != N or len(perm) != N:
        return None

    # k must be a finite number >= 0 (booleans rejected)
    if not is_finite_number(k) or k < 0:
        return None

    for i in range(N):
        # masks must be strict JSON booleans
        if type(jrc[i]) is not bool:
            return None
        if type(perm[i]) is not bool:
            return None
        pv = pre[i]
        qv = post[i]
        if pv is not None and not is_finite_number(pv):
            return None
        if qv is not None and not is_finite_number(qv):
            return None

    return pre, post, jrc, perm, float(k), N


def mean_std(values):
    """Population mean and standard deviation (divide by n)."""
    try:
        import numpy as np
        arr = np.asarray(values, dtype=np.float64)
        mu = float(np.mean(arr))
        sigma = float(np.std(arr))  # ddof=0 -> population standard deviation
        if math.isfinite(mu) and math.isfinite(sigma):
            return mu, sigma
    except Exception:
        pass
    # Pure-stdlib fallback (accurate two-pass with fsum)
    n = len(values)
    mu = math.fsum(values) / n
    var = math.fsum((v - mu) ** 2 for v in values) / n
    return float(mu), float(math.sqrt(var))


def compute(pre, post, jrc, perm, k, N):
    # Statistics domain: pixels with both pre and post observed,
    # regardless of jrc_known / permanent.
    diffs = [post[i] - pre[i] for i in range(N)
             if pre[i] is not None and post[i] is not None]
    n = len(diffs)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N,
        }

    mu, sigma = mean_std(diffs)
    threshold = mu - k * sigma

    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or jrc[i] is not True:
            flood.append(None)
        elif perm[i] is True:
            flood.append(0)
        elif (post[i] - pre[i]) < threshold:  # strictly less; equality is not flood
            flood.append(1)
        else:
            flood.append(0)

    return {
        "status": "OK",
        "n": int(n),
        "mean": float(mu),
        "std": float(sigma),
        "threshold": float(threshold),
        "flood": flood,
    }


def main():
    try:
        parsed = parse_and_validate()
        if parsed is None:
            write_invalid()
            return 0
        result = compute(*parsed)
        write_result(result)
        return 0
    except Exception:
        # Any unexpected problem: degrade gracefully, never crash.
        write_invalid()
        return 0


if __name__ == "__main__":
    sys.exit(main())
