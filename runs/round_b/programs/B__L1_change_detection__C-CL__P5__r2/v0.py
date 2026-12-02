import json
import numpy as np

def main():
    out_keys = ["status", "n", "mean", "std", "threshold", "flood"]
    def write(r):
        with open('result.json', 'w', encoding='utf-8') as f:
            json.dump(r, f, allow_nan=False)
    def invalid():
        write({"status": "INVALID_INPUT", "n": None, "mean": None, "std": None, "threshold": None, "flood": None})
    try:
        d = json.load(open('input.json', encoding='utf-8'))
        pre = d['pre_db']; post = d['post_db']; known = d['jrc_known']; perm = d['permanent']; k = d['k']
        N = len(pre)
        if not (len(post) == N and len(known) == N and len(perm) == N):
            return invalid()
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not np.isfinite(k) or k < 0:
            return invalid()
        for v in list(known) + list(perm):
            if not isinstance(v, bool):
                return invalid()
    except Exception:
        return invalid()
    valid = [pre[i] is not None and post[i] is not None for i in range(N)]
    n = sum(valid)
    if n == 0:
        return write({"status": "NO_VALID_PIXELS", "n": 0, "mean": None, "std": None, "threshold": None, "flood": [None] * N})
    D = np.array([float(post[i]) - float(pre[i]) if valid[i] else np.nan for i in range(N)])
    Dv = D[np.array(valid)]
    mu = float(Dv.mean())
    sd = float(np.sqrt(np.mean((Dv - mu) ** 2)))
    T = mu - float(k) * sd
    flood = []
    for i in range(N):
        if not valid[i] or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if D[i] < T else 0)
    write({"status": "OK", "n": int(n), "mean": mu, "std": sd, "threshold": float(T), "flood": flood})

main()
