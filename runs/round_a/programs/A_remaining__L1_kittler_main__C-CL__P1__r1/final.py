import json
import numpy as np


def out(status, s=None, t=None, j=None):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump({"status": status, "split_index": s, "threshold": t, "criterion": j}, f)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            d = json.load(f)
        edges = np.array(d["bin_edges"], dtype=float)
        w = np.array(d["counts"], dtype=float)
        if edges.ndim != 1 or w.ndim != 1 or len(edges) != len(w) + 1 or len(w) < 1:
            out("INVALID_INPUT")
            return
        if (w < 0).any() or not np.isfinite(w).all() or not np.isfinite(edges).all():
            out("INVALID_INPUT")
            return
    except Exception:
        out("INVALID_INPUT")
        return

    B = len(w)
    x = (edges[:-1] + edges[1:]) / 2.0
    total = w.sum()
    if B < 2 or total <= 0:
        out("NO_VALID_SPLIT")
        return

    pos = (w > 0).astype(int)
    cpos = np.cumsum(pos)
    npos_total = cpos[-1]
    cw = np.cumsum(w)

    use_direct = B <= 3000
    if not use_direct:
        c = float((w * x).sum() / total)
        xs = x - c
        cs1 = np.cumsum(w * xs)
        cs2 = np.cumsum(w * xs * xs)

    best = []
    for s in range(B - 1):
        n0 = cpos[s]
        n1 = npos_total - n0
        if n0 < 2 or n1 < 2:
            best.append(np.inf)
            continue
        W0 = cw[s]
        W1 = total - W0
        if W0 <= 0 or W1 <= 0:
            best.append(np.inf)
            continue
        if use_direct:
            w0 = w[:s + 1]
            x0 = x[:s + 1]
            w1 = w[s + 1:]
            x1 = x[s + 1:]
            m0 = (w0 * x0).sum() / W0
            m1 = (w1 * x1).sum() / W1
            v0 = (w0 * (x0 - m0) ** 2).sum() / W0
            v1 = (w1 * (x1 - m1) ** 2).sum() / W1
        else:
            S10 = cs1[s]
            S20 = cs2[s]
            S11 = cs1[-1] - S10
            S21 = cs2[-1] - S20
            m0 = S10 / W0
            m1 = S11 / W1
            v0 = S20 / W0 - m0 * m0
            v1 = S21 / W1 - m1 * m1
        tiny = 1e-300
        if not v0 > 0:
            v0 = tiny
        if not v1 > 0:
            v1 = tiny
        P0 = W0 / total
        P1 = W1 / total
        J = (1 + 2 * (P0 * 0.5 * np.log(v0) + P1 * 0.5 * np.log(v1))
             - 2 * (P0 * np.log(P0) + P1 * np.log(P1)))
        best.append(float(J) if np.isfinite(J) else np.inf)

    arr = np.array(best)
    if not np.isfinite(arr).any():
        out("NO_VALID_SPLIT")
        return
    jmin = arr.min()
    s = int(np.nonzero(arr <= jmin + 1e-12)[0][0])
    out("OK", s, float(edges[s + 1]), float(arr[s]))


main()
