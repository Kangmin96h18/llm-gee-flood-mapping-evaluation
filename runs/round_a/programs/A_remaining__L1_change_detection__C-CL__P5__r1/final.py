import json
import numpy as np

def main():
    out = {"status": "INVALID_INPUT", "n": None, "mean": None, "std": None, "threshold": None, "flood": None}
    try:
        d = json.load(open('input.json', encoding='utf-8'))
        pre = d['pre_db']; post = d['post_db']; kn = d['jrc_known']; pm = d['permanent']; k = d['k']
        N = len(pre)
        ok = len(post) == N and len(kn) == N and len(pm) == N and N >= 1
        ok = ok and all(type(x) is bool for x in kn) and all(type(x) is bool for x in pm)
        ok = ok and isinstance(k, (int, float)) and not isinstance(k, bool) and np.isfinite(k) and k >= 0
        for arr in (pre, post):
            for x in arr:
                if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float))):
                    ok = False
        if not ok:
            raise ValueError
    except Exception:
        json.dump(out, open('result.json', 'w', encoding='utf-8'), allow_nan=False)
        return
    valid = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(valid)
    if n == 0:
        out.update(status="NO_VALID_PIXELS", n=0, flood=[None] * N)
    else:
        D = np.array([post[i] - pre[i] for i in valid], dtype=float)
        mu = float(D.mean()); sd = float(D.std()); T = mu - k * sd
        flood = []
        for i in range(N):
            if pre[i] is None or post[i] is None or not kn[i]:
                flood.append(None)
            elif pm[i]:
                flood.append(0)
            else:
                flood.append(1 if (post[i] - pre[i]) < T else 0)
        out.update(status="OK", n=int(n), mean=mu, std=sd, threshold=float(T), flood=flood)
    json.dump(out, open('result.json', 'w', encoding='utf-8'), allow_nan=False)

main()
