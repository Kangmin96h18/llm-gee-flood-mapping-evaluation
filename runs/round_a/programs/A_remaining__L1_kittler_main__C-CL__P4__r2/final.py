import json, math
import numpy as np

def write(d):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(d, f)

def main():
    try:
        with open("input.json", encoding="utf-8") as f:
            inp = json.load(f)
        e = np.array(inp["bin_edges"], dtype=float)
        c = np.array(inp["counts"], dtype=float)
        if e.ndim != 1 or c.ndim != 1 or len(e) != len(c) + 1 or len(c) < 1:
            raise ValueError
        if (c < 0).any() or not np.isfinite(c).all() or not np.isfinite(e).all():
            raise ValueError
    except Exception:
        write({"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None})
        return
    B = len(c)
    total = c.sum()
    if B < 2 or not total > 0:
        write({"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None})
        return
    x = (e[:-1] + e[1:]) / 2
    x = x - (c * x).sum() / total
    pos = (c > 0).astype(int)
    cp = np.cumsum(pos)
    c0 = np.cumsum(c)
    c1 = np.cumsum(c * x)
    c2 = np.cumsum(c * x * x)
    T0, T1, T2 = c0[-1], c1[-1], c2[-1]
    Js = []
    for s in range(B - 1):
        if cp[s] < 2 or cp[-1] - cp[s] < 2:
            Js.append(None)
            continue
        n0 = c0[s]; n1 = T0 - n0
        if n0 <= 0 or n1 <= 0:
            Js.append(None)
            continue
        m0 = c1[s] / n0; m1 = (T1 - c1[s]) / n1
        v0 = c2[s] / n0 - m0 * m0
        v1 = (T2 - c2[s]) / n1 - m1 * m1
        tiny = 1e-300
        v0 = max(v0, tiny); v1 = max(v1, tiny)
        P0 = n0 / T0; P1 = n1 / T0
        J = 1 + 2 * (P0 * 0.5 * math.log(v0) + P1 * 0.5 * math.log(v1)) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        Js.append(J if math.isfinite(J) else None)
    valid = [j for j in Js if j is not None]
    if not valid:
        write({"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None})
        return
    m = min(valid)
    for s, j in enumerate(Js):
        if j is not None and j <= m + 1e-12:
            write({"status": "OK", "split_index": s, "threshold": float(e[s + 1]), "criterion": float(j)})
            return

main()
