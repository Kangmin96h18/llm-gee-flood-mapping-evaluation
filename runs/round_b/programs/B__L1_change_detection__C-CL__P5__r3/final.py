import json
import numpy as np

def main():
    out_keys = ['status', 'n', 'mean', 'std', 'threshold', 'flood']
    def write(r):
        with open('result.json', 'w', encoding='utf-8') as f:
            json.dump(r, f, allow_nan=False)
    def invalid():
        write({k: (('INVALID_INPUT') if k == 'status' else None) for k in out_keys})
    try:
        d = json.load(open('input.json', encoding='utf-8'))
        pre = d['pre_db']; post = d['post_db']; kn = d['jrc_known']; pm = d['permanent']; k = d['k']
        N = len(pre)
        if not (len(post) == N == len(kn) == len(pm)) or N < 1:
            return invalid()
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not np.isfinite(k) or k < 0:
            return invalid()
        for m in list(kn) + list(pm):
            if not isinstance(m, bool):
                return invalid()
        for v in list(pre) + list(post):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                return invalid()
    except Exception:
        return invalid()
    valid = [i for i in range(N) if pre[i] is not None and post[i] is not None]
    n = len(valid)
    if n == 0:
        write({'status': 'NO_VALID_PIXELS', 'n': 0, 'mean': None, 'std': None, 'threshold': None, 'flood': [None] * N})
        return
    D = np.array([float(post[i]) - float(pre[i]) for i in valid])
    mu = float(D.mean()); sd = float(D.std())
    T = mu - float(k) * sd
    flood = []
    for i in range(N):
        if pre[i] is None or post[i] is None or not kn[i]:
            flood.append(None)
        elif pm[i]:
            flood.append(0)
        else:
            flood.append(1 if (float(post[i]) - float(pre[i])) < T else 0)
    write({'status': 'OK', 'n': int(n), 'mean': mu, 'std': sd, 'threshold': float(T), 'flood': flood})

main()
