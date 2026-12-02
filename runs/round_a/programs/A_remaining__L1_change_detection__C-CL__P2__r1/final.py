import json
from pathlib import Path
import numpy as np


def invalid():
    return {"status": "INVALID_INPUT", "n": None, "mean": None,
            "std": None, "threshold": None, "flood": None}


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def compute(data):
    try:
        pre = data["pre_db"]
        post = data["post_db"]
        known = data["jrc_known"]
        perm = data["permanent"]
        k = data["k"]
    except Exception:
        return invalid()
    if not (isinstance(pre, list) and isinstance(post, list)
            and isinstance(known, list) and isinstance(perm, list)):
        return invalid()
    N = len(pre)
    if not (len(post) == N and len(known) == N and len(perm) == N) or N < 1:
        return invalid()
    if not isnum(k) or k < 0:
        return invalid()
    for v in known + perm:
        if not isinstance(v, bool):
            return invalid()
    for v in pre + post:
        if v is not None and not isnum(v):
            return invalid()

    idx = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(idx)
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "n": 0, "mean": None,
                "std": None, "threshold": None, "flood": [None] * N}
    D = np.array([float(post[i]) - float(pre[i]) for i in idx], dtype=np.float64)
    mu = float(np.mean(D))
    sd = float(np.sqrt(np.mean((D - mu) ** 2)))
    T = mu - float(k) * sd
    flood = [None] * N
    for i in idx:
        if not known[i]:
            continue
        if perm[i]:
            flood[i] = 0
        else:
            d = float(post[i]) - float(pre[i])
            flood[i] = 1 if d < T else 0
    return {"status": "OK", "n": int(n), "mean": mu, "std": sd,
            "threshold": float(T), "flood": flood}


if __name__ == "__main__":
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        res = compute(data)
    except (json.JSONDecodeError, UnicodeDecodeError):
        res = invalid()
    Path("result.json").write_text(json.dumps(res, allow_nan=False), encoding="utf-8")
