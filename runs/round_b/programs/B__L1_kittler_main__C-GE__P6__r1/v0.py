import json
import math
from pathlib import Path


def is_valid_number(val):
    if isinstance(val, bool) or val is None:
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def write_output(status, split_index=None, threshold=None, criterion=None):
    result = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        write_output("INVALID_INPUT")
        return

    if not isinstance(data, dict):
        write_output("INVALID_INPUT")
        return

    bin_edges = data.get("bin_edges")
    counts = data.get("counts")

    if not isinstance(bin_edges, list) or not isinstance(counts, list):
        write_output("INVALID_INPUT")
        return

    b_len = len(counts)
    if b_len < 1 or len(bin_edges) != b_len + 1:
        write_output("INVALID_INPUT")
        return

    if not all(is_valid_number(x) for x in bin_edges) or not all(
        is_valid_number(c) for c in counts
    ):
        write_output("INVALID_INPUT")
        return

    edges = [float(x) for x in bin_edges]
    cnts = [float(c) for c in counts]

    for i in range(b_len):
        if edges[i] >= edges[i + 1]:
            write_output("INVALID_INPUT")
            return
        if cnts[i] < 0.0:
            write_output("INVALID_INPUT")
            return

    total_count = math.fsum(cnts)
    if total_count <= 0.0 or b_len < 2:
        write_output("NO_VALID_SPLIT")
        return

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(b_len)]
    pos_flags = [1 if c > 0.0 else 0 for c in cnts]
    total_pos = sum(pos_flags)
    if total_pos < 4:
        write_output("NO_VALID_SPLIT")
        return

    candidates = []
    pos_left = 0
    for s in range(b_len - 1):
        pos_left += pos_flags[s]
        pos_right = total_pos - pos_left
        if pos_left < 2 or pos_right < 2:
            continue

        c0 = cnts[: s + 1]
        x0 = centres[: s + 1]
        c1 = cnts[s + 1 :]
        x1 = centres[s + 1 :]

        n0 = math.fsum(c0)
        n1 = math.fsum(c1)
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        p0 = n0 / total_count
        p1 = n1 / total_count

        mu0 = math.fsum(c * x for c, x in zip(c0, x0)) / n0
        mu1 = math.fsum(c * x for c, x in zip(c1, x1)) / n1

        var0 = math.fsum(c * (x - mu0) * (x - mu0) for c, x in zip(c0, x0)) / n0
        var1 = math.fsum(c * (x - mu1) * (x - mu1) for c, x in zip(c1, x1)) / n1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            candidates.append((s, j_val))

    if not candidates:
        write_output("NO_VALID_SPLIT")
        return

    j_min = min(j for _, j in candidates)
    tol = 1e-12
    for s, j_val in candidates:
        if j_val <= j_min + tol:
            write_output(
                status="OK",
                split_index=int(s),
                threshold=float(edges[s + 1]),
                criterion=float(j_val),
            )
            return

    write_output("NO_VALID_SPLIT")


if __name__ == "__main__":
    main()
