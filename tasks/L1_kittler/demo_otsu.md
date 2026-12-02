### Worked example (a different task): histogram-based Otsu thresholding

Example task: read `input.json` with `bin_edges` (B+1 increasing numbers) and `counts` (B non-negative numbers). For every split s = 0 … B−2 (class 0 = bins 0..s), compute the between-class variance P0·P1·(μ0 − μ1)² from bin centres and counts. Splits with an empty class are invalid. Select the smallest s with the maximum value. Write `result.json` with exactly `status` (`OK`, `NO_VALID_SPLIT` or `INVALID_INPUT`), `split_index`, `threshold` = bin_edges[s+1] and `criterion` = the maximum between-class variance; use null for the last three fields when status is not `OK`.

Example: bin_edges = [0, 1, 2, 3, 4], counts = [4, 1, 1, 4] → status OK, split_index 1, threshold 2.

```python
import json
import math
from pathlib import Path


def fail(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def read_input(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        edges, counts = data["bin_edges"], data["counts"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    values = list(edges) + list(counts) if isinstance(edges, list) and isinstance(counts, list) else None
    if values is None or len(counts) < 1 or len(edges) != len(counts) + 1:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        return None
    if any(b <= a for a, b in zip(edges, edges[1:])) or any(c < 0 for c in counts):
        return None
    return [float(e) for e in edges], [float(c) for c in counts]


def otsu(edges, counts):
    centres = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    total = math.fsum(counts)
    best = None
    for s in range(len(counts) - 1):
        n0 = math.fsum(counts[: s + 1])
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        mean0 = math.fsum(c * x for c, x in zip(counts[: s + 1], centres)) / n0
        mean1 = math.fsum(c * x for c, x in zip(counts[s + 1 :], centres[s + 1 :])) / n1
        score = (n0 / total) * (n1 / total) * (mean0 - mean1) ** 2
        if best is None or score > best[0]:
            best = (score, s)
    if best is None:
        return fail("NO_VALID_SPLIT")
    score, s = best
    return {"status": "OK", "split_index": s, "threshold": edges[s + 1], "criterion": score}


parsed = read_input("input.json")
result = fail("INVALID_INPUT") if parsed is None else otsu(*parsed)
Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
```
