import json
import numpy as np

def main():
    out = {"status": "INVALID_INPUT", "n": None, "mean": None, "std": None, "threshold": None, "flood": None}
    try:
        d = json.load(open('input.json', encoding='utf-8'))
        pre = d['pre_db']; post = d['post_db']; known = d['jrc_known']; perm = d['permanent']; k = d['k']
        N = len(pre)
        if not (len(post) == N and len(known) == N and len(perm) == N) or N < 1:
            raise ValueError
        for v in list(known) + list(perm):
            if not isinstance(v, bool):
                raise ValueError
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not np.isfinite(k) or k < 0:
            raise ValueError
        for v in list(pre) + list(post):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                raise ValueError
    except Exception:
        json.dump(out, open('result.json', 'w', encoding='utf-8'), allow_nan=False)
        return
    valid = [pre[i] is not None and post[i] is not None for i in range(N)]
    D = np.array([post[i] - pre[i] if valid[i] else np.nan for i in range(N)], dtype=float)
    n = sum(valid)
    if n == 0:
        res = {"status": "NO_VALID_PIXELS", "n": 0, "mean": None, "std": None, "threshold": None, "flood": [None] * N}
    else:
        dv = D[np.array(valid)]
        mu = float(dv.mean()); sd = float(dv.std())
        T = mu - float(k) * sd
        fl = []
        for i in range(N):
            if not valid[i] or not known[i]:
                fl.append(None)
            elif perm[i]:
                fl.append(0)
            else:
                fl.append(1 if D[i] < T else 0)
        res = {"status": "OK", "n": int(n), "mean": mu, "std": sd, "threshold": float(T), "flood": fl}
    json.dump(res, open('result.json', 'w', encoding='utf-8'), allow_nan=False)

main()
