import json, math
import numpy as np

def out(d):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(d, f)

def main():
    try:
        with open("input.json", encoding="utf-8") as f:
            d = json.load(f)
        e = np.array(d["bin_edges"], dtype=float)
        c = np.array(d["counts"], dtype=float)
        if e.ndim != 1 or c.ndim != 1 or len(e) != len(c) + 1 or len(c) < 1:
            raise ValueError
        if np.any(c < 0) or not np.all(np.isfinite(c)) or not np.all(np.isfinite(e)):
            raise ValueError
    except Exception:
        out({"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None})
        return
    nores = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    B = len(c)
    total = float(c.sum())
    if B < 2 or total <= 0:
        out(nores)
        return
    x = (e[:-1] + e[1:]) / 2.0
    x = x - x.mean()
    pos = np.concatenate([[0], np.cumsum(c > 0)])
    Js = {}
    for s in range(B - 1):
        if pos[s + 1] < 2 or pos[B] - pos[s + 1] < 2:
            continue
        J = 0.0
        ok = True
        terms = []
        for cc, xx in ((c[:s + 1], x[:s + 1]), (c[s + 1:], x[s + 1:])):
            w = float(cc.sum())
            if w <= 0:
                ok = False
                break
            P = w / total
            m = float((cc * xx).sum()) / w
            v = float((cc * (xx - m) ** 2).sum()) / w
            if not (v > 0) or not math.isfinite(v):
                ok = False
                break
            terms.append(P * math.log(math.sqrt(v)) - P * math.log(P))
        if not ok:
            continue
        J = 1 + 2 * (terms[0] + terms[1])
        if math.isfinite(J):
            Js[s] = J
    if not Js:
        out(nores)
        return
    jm = min(Js.values())
    for s in sorted(Js):
        if Js[s] <= jm + 1e-12:
            out({"status": "OK", "split_index": int(s), "threshold": float(e[s + 1]), "criterion": float(Js[s])})
            return

main()
