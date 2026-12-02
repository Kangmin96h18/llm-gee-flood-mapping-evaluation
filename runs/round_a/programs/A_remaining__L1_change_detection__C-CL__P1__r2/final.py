import json
import math
import numpy as np


def write(obj):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False)


def invalid():
    write({"status": "INVALID_INPUT", "n": None, "mean": None,
           "std": None, "threshold": None, "flood": None})


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            d = json.load(f)
        pre = d["pre_db"]
        post = d["post_db"]
        known = d["jrc_known"]
        perm = d["permanent"]
        k = d["k"]
        if not (isinstance(pre, list) and isinstance(post, list)
                and isinstance(known, list) and isinstance(perm, list)):
            return invalid()
        N = len(pre)
        if not (len(post) == N and len(known) == N and len(perm) == N):
            return invalid()
        if not isnum(k) or k < 0:
            return invalid()
        for v in known + perm:
            if not isinstance(v, bool):
                return invalid()
        for v in pre + post:
            if v is not None and not isnum(v):
                return invalid()
    except Exception:
        return invalid()

    valid = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(valid)
    if n == 0:
        write({"status": "NO_VALID_PIXELS", "n": 0, "mean": None,
               "std": None, "threshold": None, "flood": [None] * N})
        return
    D = np.array([float(post[i]) - float(pre[i]) for i in valid], dtype=np.float64)
    mu = float(D.mean())
    var = float(np.mean((D - mu) ** 2))
    sigma = math.sqrt(var) if var > 0 else 0.0
    T = mu - float(k) * sigma
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if (float(post[i]) - float(pre[i])) < T else 0)
    write({"status": "OK", "n": int(n), "mean": mu, "std": float(sigma),
           "threshold": float(T), "flood": flood})


main()
