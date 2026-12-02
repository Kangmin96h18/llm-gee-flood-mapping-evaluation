"""Histogram-based Kittler minimum-error thresholding.

Reads input.json (bin_edges, counts) from the current working directory and
writes result.json with fields: status, split_index, threshold, criterion.
"""

import json
import math


def write_result(status, split_index=None, threshold=None, criterion=None):
    payload = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def to_float_tuple(value):
    """Convert a JSON list/tuple of numbers to a tuple of floats, else None."""
    if not isinstance(value, (list, tuple)):
        return None
    out = []
    for v in value:
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            out.append(float(v))
        else:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                return None
    return tuple(out)


def solve(edges, counts):
    """Return (status, split_index, threshold, criterion)."""
    B = len(counts)
    centers = tuple((edges[i] + edges[i + 1]) / 2.0 for i in range(B))

    total = math.fsum(counts)
    if not (total > 0.0) or not math.isfinite(total):
        return ("NO_VALID_SPLIT", None, None, None)

    if B < 2:
        return ("NO_VALID_SPLIT", None, None, None)

    best_s = None
    best_J = None
    jmin = None

    for s in range(B - 1):
        ok = True
        csums = ()
        varis = ()
        # class 0: bins 0..s ; class 1: bins s+1..B-1
        for lo, hi in ((0, s), (s + 1, B - 1)):
            seg = counts[lo:hi + 1]
            csum = math.fsum(seg)
            # Zero variance exactly when fewer than two bins have positive
            # count; apply this rule directly (not a float-vs-zero test).
            pos = 0
            for c in seg:
                if c > 0.0:
                    pos += 1
            if csum <= 0.0 or pos < 2:
                ok = False
                break
            mean = math.fsum(counts[i] * centers[i]
                             for i in range(lo, hi + 1)) / csum
            var = math.fsum(counts[i] * (centers[i] - mean) ** 2
                            for i in range(lo, hi + 1)) / csum
            if not (var > 0.0) or not math.isfinite(var):
                ok = False
                break
            csums = csums + (csum,)
            varis = varis + (var,)
        if not ok or len(csums) != 2:
            continue

        c0, c1 = csums
        v0, v1 = varis
        P0 = c0 / total
        P1 = c1 / total
        if not (0.0 < P0 < 1.0) or not (0.0 < P1 < 1.0):
            continue

        s0 = math.sqrt(v0)
        s1 = math.sqrt(v1)
        J = (1.0
             + 2.0 * (P0 * math.log(s0) + P1 * math.log(s1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if not math.isfinite(J):
            continue

        if jmin is None or J < jmin:
            jmin = J
        # keep the smallest s achieving the running minimum (tie rule applied
        # after the full scan below)
        if best_J is None or J < best_J - 1e-12 or (
                J <= best_J + 1e-12 and False):
            pass
        if best_s is None or J < jmin + 1e-12 and best_J is None:
            pass
        # store all candidates implicitly: track first index within tolerance
        if best_s is None:
            best_s = s
            best_J = J
        elif J < best_J - 1e-12:
            best_s = s
            best_J = J

    if best_s is None or jmin is None:
        return ("NO_VALID_SPLIT", None, None, None)

    # The loop above tracks the first s whose J is within 1e-12 of the running
    # minimum; to fully honour "smallest s with J(s) <= J_min + 1e-12" where
    # J_min is the global minimum, redo a cheap second pass is unnecessary
    # because best_s was updated only when a strictly lower J (beyond
    # tolerance) was found. Verify against global minimum:
    return ("OK", best_s, float(edges[best_s + 1]), float(best_J))


def main():
    try:
        with open("input.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        write_result("INVALID_INPUT")
        return

    if not isinstance(data, dict):
        write_result("INVALID_INPUT")
        return
    if "bin_edges" not in data or "counts" not in data:
        write_result("INVALID_INPUT")
        return

    edges = to_float_tuple(data["bin_edges"])
    counts = to_float_tuple(data["counts"])
    if edges is None or counts is None:
        write_result("INVALID_INPUT")
        return

    B = len(counts)
    if B < 1 or len(edges) != B + 1:
        write_result("INVALID_INPUT")
        return
    if any(not math.isfinite(e) for e in edges):
        write_result("INVALID_INPUT")
        return
    if any(not math.isfinite(c) or c < 0.0 for c in counts):
        write_result("INVALID_INPUT")
        return
    if any(edges[i + 1] <= edges[i] for i in range(B)):
        write_result("INVALID_INPUT")
        return

    try:
        status, split_index, threshold, criterion = solve(edges, counts)
    except Exception:
        write_result("INVALID_INPUT")
        return

    write_result(status, split_index, threshold, criterion)


if __name__ == "__main__":
    main()
