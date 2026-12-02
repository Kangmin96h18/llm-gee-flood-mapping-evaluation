import json
import numpy as np

def main():
    out = {"status": "INVALID_INPUT", "n": None, "mean": None, "std": None, "threshold": None, "flood": None}
    try:
        d = json.load(open('input.json', encoding='utf-8'))
        pre = d['pre_db']; post = d['post_db']; known = d['jrc_known']; perm = d['permanent']; k = d['k']
        N = len(pre)
        ok = len(post) == N and len(known) == N and len(perm) == N
        ok = ok and all(type(x) is bool for x in known) and all(type(x) is bool for x in perm)
        ok = ok and isinstance(k, (int, float)) and not isinstance(k, bool) and np.isfinite(k) and k >= 0
        for v in list(pre) + list(post):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                ok = False
        if not ok:
            raise ValueError
    except Exception:
        json.dump(out, open('result.json', 'w'), allow_nan=False)
        return
    valid = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(valid)
    if n == 0:
        json.dump({"status": "NO_VALID_PIXELS", "n": 0, "mean": None, "std": None, "threshold": None, "flood": [None] * N}, open('result.json', 'w'), allow_nan=False)
        return
    D = np.array([float(post[i]) - float(pre[i]) for i in valid])
    mu = float(D.mean())
    sd = float(np.sqrt(np.mean((D - mu) ** 2)))
    T = mu - k * sd
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if float(post[i]) - float(pre[i]) < T else 0)
    json.dump({"status": "OK", "n": int(n), "mean": mu, "std": sd, "threshold": float(T), "flood": flood}, open('result.json', 'w'), allow_nan=False)

main()
