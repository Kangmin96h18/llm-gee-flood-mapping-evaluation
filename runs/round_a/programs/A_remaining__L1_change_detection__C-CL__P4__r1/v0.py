import json
import math
import numpy as np


def main():
    out_null = {"status": "INVALID_INPUT", "n": None, "mean": None,
                "std": None, "threshold": None, "flood": None}
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            d = json.load(f)
        pre = d["pre_db"]
        post = d["post_db"]
        jk = d["jrc_known"]
        pm = d["permanent"]
        k = d["k"]
        ok = isinstance(pre, list) and isinstance(post, list) and isinstance(jk, list) and isinstance(pm, list)
        if ok:
            N = len(pre)
            ok = len(post) == N and len(jk) == N and len(pm) == N
        if ok:
            ok = all(isinstance(x, bool) for x in jk) and all(isinstance(x, bool) for x in pm)
        if ok:
            ok = isinstance(k, (int, float)) and not isinstance(k, bool) and math.isfinite(k) and k >= 0
        if ok:
            for x in pre + post:
                if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float))):
                    ok = False
                    break
        if not ok:
            raise ValueError
    except Exception:
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(out_null, f)
        return

    N = len(pre)
    valid = [pre[i] is not None and post[i] is not None for i in range(N)]
    n = sum(valid)
    if n == 0:
        res = {"status": "NO_VALID_PIXELS", "n": 0, "mean": None, "std": None,
               "threshold": None, "flood": [None] * N}
    else:
        D = np.array([float(post[i]) - float(pre[i]) if valid[i] else 0.0 for i in range(N)])
        Dv = D[np.array(valid)]
        mu = float(np.mean(Dv))
        sd = float(np.sqrt(np.mean((Dv - mu) ** 2)))
        T = mu - float(k) * sd
        flood = []
        for i in range(N):
            if not valid[i] or not jk[i]:
                flood.append(None)
            elif pm[i]:
                flood.append(0)
            else:
                flood.append(1 if D[i] < T else 0)
        res = {"status": "OK", "n": int(n), "mean": mu, "std": sd,
               "threshold": float(T), "flood": flood}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(res, f)


main()
