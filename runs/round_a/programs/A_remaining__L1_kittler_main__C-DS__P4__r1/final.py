import json
import math
import os


def write_result(obj, path="result.json"):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, allow_nan=False)
    except Exception:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"status": "INVALID_INPUT", "split_index": None,
                       "threshold": None, "criterion": None}, f)


def make(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def to_float_list(seq):
    out = []
    for v in seq:
        if isinstance(v, bool):
            raise ValueError("bool not allowed")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("non-finite")
        out.append(fv)
    return out


def direct_var(zs, cs, a, b):
    M = 0.0
    S1 = 0.0
    for i in range(a, b + 1):
        c = cs[i]
        if c == 0.0:
            continue
        M += c
        S1 += c * zs[i]
    if M <= 0.0:
        return 0.0
    m = S1 / M
    s2 = 0.0
    for i in range(a, b + 1):
        c = cs[i]
        if c == 0.0:
            continue
        d = zs[i] - m
        s2 += c * d * d
    return s2 / M


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result(make("INVALID_INPUT"))
        return

    if not isinstance(data, dict):
        write_result(make("INVALID_INPUT"))
        return

    raw_edges = data.get("bin_edges")
    raw_counts = data.get("counts")
    if not isinstance(raw_edges, (list, tuple)) or not isinstance(raw_counts, (list, tuple)):
        write_result(make("INVALID_INPUT"))
        return

    try:
        edges = to_float_list(raw_edges)
        counts = to_float_list(raw_counts)
    except Exception:
        write_result(make("INVALID_INPUT"))
        return

    B = len(counts)
    if B < 1 or len(edges) != B + 1:
        write_result(make("INVALID_INPUT"))
        return
    for c in counts:
        if c < 0.0:
            write_result(make("INVALID_INPUT"))
            return

    total = 0.0
    for c in counts:
        total += c
    if not math.isfinite(total) or total <= 0.0:
        write_result(make("NO_VALID_SPLIT"))
        return

    xs = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    xref = xs[0]
    zs = [x - xref for x in xs]

    pc = [0.0] * (B + 1)
    p1 = [0.0] * (B + 1)
    p2 = [0.0] * (B + 1)
    pn = [0] * (B + 1)
    for i in range(B):
        c = counts[i]
        z = zs[i]
        pc[i + 1] = pc[i] + c
        p1[i + 1] = p1[i] + c * z
        p2[i + 1] = p2[i] + c * z * z
        pn[i + 1] = pn[i] + (1 if c > 0.0 else 0)

    Jlist = [None] * max(B - 1, 0)
    Jbest = None

    for s in range(B - 1):
        if pn[s + 1] < 2:
            continue
        if (pn[B] - pn[s + 1]) < 2:
            continue
        M0 = pc[s + 1]
        M1 = total - M0
        if M0 <= 0.0 or M1 <= 0.0:
            continue

        m0 = p1[s + 1] / M0
        v0 = p2[s + 1] / M0 - m0 * m0
        if not (v0 > 0.0) or not math.isfinite(v0):
            v0 = direct_var(zs, counts, 0, s)
        if not (v0 > 0.0) or not math.isfinite(v0):
            continue

        S1a = p1[B] - p1[s + 1]
        S2a = p2[B] - p2[s + 1]
        m1 = S1a / M1
        v1 = S2a / M1 - m1 * m1
        if not (v1 > 0.0) or not math.isfinite(v1):
            v1 = direct_var(zs, counts, s + 1, B - 1)
        if not (v1 > 0.0) or not math.isfinite(v1):
            continue

        P0 = M0 / total
        P1 = M1 / total
        try:
            J = (1.0
                 + 2.0 * (P0 * 0.5 * math.log(v0) + P1 * 0.5 * math.log(v1))
                 - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if not math.isfinite(J):
            continue

        Jlist[s] = J
        if Jbest is None or J < Jbest:
            Jbest = J

    if Jbest is None:
        write_result(make("NO_VALID_SPLIT"))
        return

    limit = Jbest + 1e-12
    for s in range(B - 1):
        j = Jlist[s]
        if j is not None and j <= limit:
            write_result({
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edges[s + 1]),
                "criterion": float(j),
            })
            return

    write_result(make("NO_VALID_SPLIT"))


if __name__ == "__main__":
    main()
