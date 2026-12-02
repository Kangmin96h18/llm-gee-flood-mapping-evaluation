import json, math
import numpy as np

def write(d):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(d, f)

def out(status, s=None, t=None, j=None):
    write({"status": status, "split_index": s, "threshold": t, "criterion": j})

def main():
    try:
        with open("input.json", encoding="utf-8") as f:
            d = json.load(f)
        edges = np.array(d["bin_edges"], dtype=float)
        counts = np.array(d["counts"], dtype=float)
        if edges.ndim != 1 or counts.ndim != 1 or len(edges) != len(counts) + 1 or len(counts) < 1:
            return out("INVALID_INPUT")
        if not np.all(np.isfinite(counts)) or np.any(counts < 0) or not np.all(np.isfinite(edges)):
            return out("INVALID_INPUT")
    except Exception:
        return out("INVALID_INPUT")

    B = len(counts)
    total = counts.sum()
    if B < 2 or total <= 0:
        return out("NO_VALID_SPLIT")
    x = (edges[:-1] + edges[1:]) / 2
    pos = (counts > 0).astype(int)
    cpos = np.cumsum(pos)
    npos_total = cpos[-1]
    best = []
    for s in range(B - 1):
        n0 = cpos[s]
        n1 = npos_total - n0
        if n0 < 2 or n1 < 2:
            best.append(math.inf)
            continue
        c0 = counts[:s + 1]; x0 = x[:s + 1]
        c1 = counts[s + 1:]; x1 = x[s + 1:]
        w0 = c0.sum(); w1 = c1.sum()
        if w0 <= 0 or w1 <= 0:
            best.append(math.inf)
            continue
        m0 = (c0 * x0).sum() / w0
        m1 = (c1 * x1).sum() / w1
        v0 = (c0 * (x0 - m0) ** 2).sum() / w0
        v1 = (c1 * (x1 - m1) ** 2).sum() / w1
        if not (v0 > 0 and v1 > 0):
            best.append(math.inf)
            continue
        p0 = w0 / total; p1 = w1 / total
        J = 1 + 2 * (p0 * 0.5 * math.log(v0) + p1 * 0.5 * math.log(v1)) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        best.append(J if math.isfinite(J) else math.inf)
    jmin = min(best)
    if not math.isfinite(jmin):
        return out("NO_VALID_SPLIT")
    for s, J in enumerate(best):
        if math.isfinite(J) and J <= jmin + 1e-12:
            return out("OK", s, float(edges[s + 1]), float(J))

main()
