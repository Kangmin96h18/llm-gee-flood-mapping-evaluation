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
    except Exception:
        invalid()
        return
    try:
        if not (isinstance(pre, list) and isinstance(post, list) and isinstance(known, list) and isinstance(perm, list)):
            raise ValueError
        N = len(pre)
        if not (len(post) == N and len(known) == N and len(perm) == N):
            raise ValueError
        if not isnum(k) or k < 0:
            raise ValueError
        for v in known + perm:
            if not isinstance(v, bool):
                raise ValueError
        for v in pre + post:
            if v is not None and not isnum(v):
                raise ValueError
    except Exception:
        invalid()
        return

    valid = [pre[i] is not None and post[i] is not None for i in range(N)]
    n = sum(valid)
    if n == 0:
        write({"status": "NO_VALID_PIXELS", "n": 0, "mean": None,
               "std": None, "threshold": None, "flood": [None] * N})
        return
    D = np.array([float(post[i]) - float(pre[i]) for i in range(N) if valid[i]], dtype=np.float64)
    mu = float(D.mean())
    sd = float(np.sqrt(np.mean((D - mu) ** 2)))
    T = mu - float(k) * sd
    flood = []
    for i in range(N):
        if not valid[i] or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if (float(post[i]) - float(pre[i])) < T else 0)
    write({"status": "OK", "n": int(n), "mean": mu, "std": sd,
           "threshold": float(T), "flood": flood})


main()
