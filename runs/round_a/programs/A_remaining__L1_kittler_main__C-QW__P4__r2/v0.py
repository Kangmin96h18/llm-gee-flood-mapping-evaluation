import json
import math

import numpy as np


def write_result(status, split_index, threshold, criterion):
    out = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
        f.write("\n")


def invalid_input():
    write_result("INVALID_INPUT", None, None, None)


def no_valid_split():
    write_result("NO_VALID_SPLIT", None, None, None)


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        edges_raw = data["bin_edges"]
        counts_raw = data["counts"]
        if not isinstance(edges_raw, (list, tuple)):
            invalid_input()
            return
        if not isinstance(counts_raw, (list, tuple)):
            invalid_input()
            return
        edges = np.asarray(edges_raw, dtype=float)
        counts = np.asarray(counts_raw, dtype=float)
    except Exception:
        invalid_input()
        return

    B = counts.size
    if edges.size != B + 1 or B < 1:
        invalid_input()
        return
    if not np.all(np.isfinite(edges)) or not np.all(np.isfinite(counts)):
        invalid_input()
        return
    if np.any(counts < 0):
        invalid_input()
        return
    if not np.all(np.diff(edges) > 0):
        invalid_input()
        return

    total = float(np.sum(counts))

    # No candidate splits, or no mass at all -> no acceptable split exists.
    if B < 2 or total <= 0.0:
        no_valid_split()
        return

    centers = 0.5 * (edges[:-1] + edges[1:])
    pos = (counts > 0).astype(np.int64)
    total_pos = int(np.sum(pos))

    # Prefix sums with a shift origin near the data for numerical stability.
    x0 = float(centers[0])
    d = centers - x0
    cM = np.cumsum(counts)          # class-0 mass for s = 0..B-1 (inclusive)
    c1 = np.cumsum(counts * d)      # class-0 first moment (shifted)
    c2 = np.cumsum(counts * d * d)  # class-0 second moment (shifted)
    cP = np.cumsum(pos)             # class-0 positive-bin count

    # Splits s = 0 .. B-2 correspond to prefix index s (inclusive).
    m0 = cM[:-1]
    m1 = total - m0
    q0 = cP[:-1]
    q1 = total_pos - q0

    # A class has zero variance exactly when fewer than two of its bins have
    # a positive count; that rule also covers empty classes (zero mass).
    valid = (q0 >= 2) & (q1 >= 2) & (m0 > 0.0) & (m1 > 0.0)
    if not np.any(valid):
        no_valid_split()
        return

    S1_0 = c1[:-1]
    S2_0 = c2[:-1]
    S1_1 = float(c1[-1]) - S1_0
    S2_1 = float(c2[-1]) - S2_0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mu0 = S1_0 / m0
        mu1 = S1_1 / m1
        var0 = S2_0 / m0 - mu0 * mu0
        var1 = S2_1 / m1 - mu1 * mu1

    # Splits that are valid by the positive-bin rule but whose one-pass
    # variance came out non-positive/non-finite due to rounding are
    # recomputed exactly with a two-pass formula (no floor is added).
    bad = valid & (
        ~np.isfinite(var0) | ~np.isfinite(var1) | (var0 <= 0.0) | (var1 <= 0.0)
    )
    if np.any(bad):
        for s in np.flatnonzero(bad):
            s = int(s)
            a = counts[: s + 1]
            xa = centers[: s + 1]
            b = counts[s + 1:]
            xb = centers[s + 1:]
            ma = float(np.sum(a))
            mb = float(np.sum(b))
            mua = float(np.sum(a * xa)) / ma
            mub = float(np.sum(b * xb)) / mb
            var0[s] = float(np.sum(a * (xa - mua) ** 2)) / ma
            var1[s] = float(np.sum(b * (xb - mub) ** 2)) / mb
        valid = valid & np.isfinite(var0) & np.isfinite(var1) & (var0 > 0.0) & (var1 > 0.0)
        if not np.any(valid):
            no_valid_split()
            return

    P0 = m0 / total
    P1 = m1 / total
    sigma0 = np.sqrt(var0)
    sigma1 = np.sqrt(var1)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        Jv = (
            1.0
            + 2.0 * (P0 * np.log(sigma0) + P1 * np.log(sigma1))
            - 2.0 * (P0 * np.log(P0) + P1 * np.log(P1))
        )

    J = np.where(valid & np.isfinite(Jv), Jv, np.inf)
    if not np.any(np.isfinite(J)):
        no_valid_split()
        return

    Jmin = float(np.min(J))
    sel = int(np.flatnonzero(J <= Jmin + 1e-12)[0])

    threshold = float(edges[sel + 1])
    criterion = float(J[sel])
    if not (math.isfinite(threshold) and math.isfinite(criterion)):
        no_valid_split()
        return

    write_result("OK", sel, threshold, criterion)


if __name__ == "__main__":
    main()
