"""Offline end-to-end check with scripted mock responses (no API keys, no GEE).

Three scripted trajectories exercise: success on the first attempt; a crash that
is repaired after feedback; and a missing code block followed by a program that
passes the public checks but fails hidden tests (runnable-but-wrong).
"""

from __future__ import annotations

import csv
import shutil
import tempfile
from pathlib import Path

from floodeval.llm import LLMClient, ModelSpec, mock_transport
from floodeval.tasks import ROOT, evaluator_dir

CRASHING = "```python\nimport json\nraise RuntimeError('deliberate crash')\n```"

# Plausible but wrong: tests variance == 0 numerically instead of the bin-count rule.
NAIVE_VARIANCE = '''```python
import json, math
from pathlib import Path
d = json.loads(Path("input.json").read_text())
e, c = d["bin_edges"], d["counts"]
x = [(a + b) / 2 for a, b in zip(e, e[1:])]
N = sum(c); best = None
for s in range(len(c) - 1):
    ok = True; g = []
    for lo, hi in ((0, s + 1), (s + 1, len(c))):
        cs, xs = c[lo:hi], x[lo:hi]; n = sum(cs)
        if n <= 0: ok = False; break
        m = sum(a * b for a, b in zip(cs, xs)) / n
        v = sum(a * (b - m) ** 2 for a, b in zip(cs, xs)) / n
        if v <= 0: ok = False; break
        g.append((n / N, math.sqrt(v)))
    if not ok: continue
    (p0, s0), (p1, s1) = g
    J = 1 + 2 * (p0 * math.log(s0) + p1 * math.log(s1)) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
    if best is None or J < best[0] - 1e-12: best = (J, s)
r = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
if best: r = {"status": "OK", "split_index": best[1], "threshold": e[best[1] + 1], "criterion": best[0]}
Path("result.json").write_text(json.dumps(r))
```'''


def _reference_answer() -> str:
    code = (evaluator_dir("L1_kittler") / "reference_a_numpy.py").read_text(encoding="utf-8")
    return "Here is the program.\n\n```python\n" + code + "\n```\n"


def run_selftest(keep_dir: Path | None = None) -> int:
    from floodeval.grade import grade_run
    from floodeval.runner import run_plan

    scripts = {
        "MOCK_GOOD": [_reference_answer()],
        "MOCK_REPAIR": [CRASHING, _reference_answer()],
        "MOCK_WRONG": ["I think the answer is to threshold the histogram.", NAIVE_VARIANCE],
    }
    models = {name: ModelSpec(id=name, provider="mock", model=name) for name in scripts}

    def factory(spec: ModelSpec) -> LLMClient:
        return LLMClient(spec, transport=mock_transport(list(scripts[spec.id])))

    root = Path(tempfile.mkdtemp(prefix="floodeval_selftest_"))
    try:
        plan = {"run_name": "selftest", "models": list(scripts), "prompts": ["P1"],
                "tasks": ["L1_kittler"], "repeats": 1, "max_repairs": 2,
                "feedback_max_chars": 8000, "order_seed": 1, "python": None}
        run_dir = run_plan(plan, models, runs_root=root, client_factory=factory, log=lambda _: None)
        summary = grade_run(run_dir, log=lambda _: None)
        with open(summary, encoding="utf-8") as handle:
            rows = {r["model_id"]: r for r in csv.DictReader(handle)}
        expected = {
            "MOCK_GOOD": ("public_checks_passed", "1", "True", "True"),
            "MOCK_REPAIR": ("public_checks_passed", "2", "False", "True"),
            "MOCK_WRONG": ("public_checks_passed", "2", "False", "False"),
        }
        failures = []
        for model, (outcome, n_versions, initial, final) in expected.items():
            row = rows[model]
            got = (row["outcome"], row["n_versions"], row["initial_strict_success"], row["final_strict_success"])
            status = "ok" if got == (outcome, n_versions, initial, final) else "MISMATCH"
            if status != "ok":
                failures.append(model)
            print(f"{model:<12} outcome={got[0]:<22} versions={got[1]} "
                  f"initial_strict={got[2]:<5} final_strict={got[3]:<5} [{status}]")
        print("SELFTEST PASSED" if not failures else f"SELFTEST FAILED: {failures}")
        if keep_dir:
            shutil.copytree(run_dir, keep_dir, dirs_exist_ok=True)
            print(f"Selftest run copied to {keep_dir}")
        return 0 if not failures else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)
