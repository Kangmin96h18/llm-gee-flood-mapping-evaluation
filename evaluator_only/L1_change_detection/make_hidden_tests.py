"""Build hidden_tests.json for L1_change_detection and cross-check two independent references.

Run from the repository root:  python evaluator_only/L1_change_detection/make_hidden_tests.py
Fails if references A and B disagree, if any pixel difference lies within 1e-6 dB of the
threshold (except in the zero-variance fixture, where equality is exact by construction),
or if a fixture designed to catch one error does not actually change the result.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A, B = _load("reference_a_numpy"), _load("reference_b_python")


class Rng:
    """Small deterministic generator (LCG + Box-Muller), independent of library versions."""

    def __init__(self, seed):
        self.state = seed

    def uniform(self):
        self.state = (1103515245 * self.state + 12345) % 2 ** 31
        return (self.state + 0.5) / 2 ** 31

    def normal(self, mean, sd):
        u1, u2 = self.uniform(), self.uniform()
        return mean + sd * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def scene(n, seed, flood_share=0.08, null_share=0.03, unknown_share=0.05, perm_share=0.04):
    """Synthetic pre/post VV pixels in dB with flooding, permanent water and gaps."""
    r = Rng(seed)
    pre, post, known, perm = [], [], [], []
    for _ in range(n):
        u = r.uniform()
        is_perm = u < perm_share
        is_flood = perm_share <= u < perm_share + flood_share
        a = r.normal(-21.0, 1.5) if is_perm else r.normal(-9.0, 2.5)
        if is_perm:
            b = r.normal(-21.0, 1.5)
        elif is_flood:
            b = r.normal(-19.0, 2.0)
        else:
            b = a + r.normal(0.0, 1.2)
        pre.append(None if r.uniform() < null_share else round(a, 4))
        post.append(None if r.uniform() < null_share else round(b, 4))
        kn = r.uniform() >= unknown_share
        known.append(kn)
        perm.append(bool(is_perm and kn))
    return {"pre_db": pre, "post_db": post, "jrc_known": known, "permanent": perm, "k": 1.5}


def with_(data, **changes):
    out = json.loads(json.dumps(data))
    out.update(changes)
    return out


def fixtures():
    items = []
    base = scene(400, 11)
    items.append(("ordinary_400", "400 pixels with flooding, permanent water, gaps and unknown JRC", base))
    items.append(("large_5000", "5000 pixels; accumulation order must not matter", scene(5000, 23)))
    items.append(("k_from_input", "k = 2.0 is read from the input", with_(base, k=2.0)))
    items.append(("k_zero", "k = 0: threshold equals the mean", with_(base, k=0.0)))
    # Statistics domain: pixels with unknown JRC status or permanent water still enter mu and sigma.
    dom = scene(60, 5, unknown_share=0.0, perm_share=0.0, flood_share=0.1)
    for i in range(6):
        dom["pre_db"][i], dom["post_db"][i] = -8.0, -30.0 - i
        dom["jrc_known"][i] = (i % 2 == 0)
        dom["permanent"][i] = (i % 2 == 0)
    items.append(("stats_include_masked_jrc", "six extreme pixels with permanent or unknown JRC status still count in mu and sigma", dom))
    # Population versus sample standard deviation on a small sample.
    items.append(("small_sample", "n = 6; population sigma required",
                  {"pre_db": [-10.0] * 6, "post_db": [-9.0, -11.0, -9.0, -11.0, -10.0, -11.1],
                   "jrc_known": [True] * 6, "permanent": [False] * 6, "k": 1.0}))
    items.append(("single_pixel", "n = 1: sigma is 0 and the threshold equals the only difference; no flood",
                  {"pre_db": [None, -12.0, -8.0], "post_db": [-15.0, None, -14.0],
                   "jrc_known": [True, True, True], "permanent": [False, False, False], "k": 1.5}))
    items.append(("zero_variance_equality", "all differences equal 2 dB: D equals the threshold, which is not flood",
                  {"pre_db": [-12.0, -10.0, -8.0, -6.0], "post_db": [-10.0, -8.0, -6.0, -4.0],
                   "jrc_known": [True] * 4, "permanent": [False] * 4, "k": 1.5}))
    items.append(("no_valid_pixels", "no pixel is valid on both dates",
                  {"pre_db": [None, -10.0, None], "post_db": [-12.0, None, None],
                   "jrc_known": [True, True, False], "permanent": [False, False, False], "k": 1.5}))
    perm = scene(80, 7, perm_share=0.0, unknown_share=0.0)
    perm["pre_db"][0], perm["post_db"][0], perm["permanent"][0] = -9.0, -25.0, True
    perm["pre_db"][1], perm["post_db"][1], perm["jrc_known"][1] = -9.0, -25.0, False
    items.append(("permanent_and_unknown", "a strong decrease on permanent water is 0; on unknown JRC status it is null", perm))
    asym = scene(300, 31, flood_share=0.2)
    items.append(("order_and_units", "many strong decreases; reversed order or linear units change the result", asym))
    return items


def invalid():
    good = {"pre_db": [-10.0, -9.0], "post_db": [-12.0, -9.5], "jrc_known": [True, True],
            "permanent": [False, False], "k": 1.5}
    return [
        ("invalid_length_mismatch", "arrays of different length", with_(good, post_db=[-12.0])),
        ("invalid_negative_k", "k < 0", with_(good, k=-1.0)),
        ("invalid_non_boolean_mask", "jrc_known contains a number", with_(good, jrc_known=[1, True])),
    ]


def agree(a, b):
    if a["status"] != b["status"] or a["n"] != b["n"] or a["flood"] != b["flood"]:
        return False
    for f in ("mean", "std", "threshold"):
        if (a[f] is None) != (b[f] is None):
            return False
        if a[f] is not None and abs(a[f] - b[f]) > 1e-10 * max(1.0, abs(a[f])):
            return False
    return True


def margin_ok(data, res):
    if res["status"] != "OK" or res["std"] == 0:
        return True
    for a, b in zip(data["pre_db"], data["post_db"]):
        if a is not None and b is not None and abs((b - a) - res["threshold"]) < 1e-6:
            return False
    return True


def variant(data, *, reverse=False, linear=False, sample=False, domain_known=False):
    """Result of a common mistake, used only to confirm that fixtures discriminate."""
    d, keep = [], []
    for a, b, kn, pm in zip(data["pre_db"], data["post_db"], data["jrc_known"], data["permanent"]):
        if a is None or b is None:
            continue
        if domain_known and (not kn or pm):
            continue
        if linear:
            d.append(10 ** (b / 10) / 10 ** (a / 10) if not reverse else 10 ** (a / 10) / 10 ** (b / 10))
        else:
            d.append(a - b if reverse else b - a)
    n = len(d)
    if n < 2:
        return None
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1 if sample else n)
    t = mean - data["k"] * math.sqrt(var)
    out = []
    for a, b, kn, pm in zip(data["pre_db"], data["post_db"], data["jrc_known"], data["permanent"]):
        if a is None or b is None or not kn:
            out.append(None)
        elif pm:
            out.append(0)
        else:
            x = (10 ** (b / 10) / 10 ** (a / 10)) if linear else (a - b if reverse else b - a)
            out.append(int(x < t))
    return out


def main():
    rows, problems = [], []
    for name, description, data in fixtures():
        a, b = A.solve(data), B.solve(data)
        if not agree(a, b):
            problems.append(f"{name}: references disagree: A={a['status']},{a['n']},{a['threshold']} B={b['status']},{b['n']},{b['threshold']}")
        if not margin_ok(data, a):
            problems.append(f"{name}: a difference lies within 1e-6 dB of the threshold")
        exp = {"status": a["status"], "n": a["n"], "flood": a["flood"]}
        if a["status"] == "OK":
            exp.update(mean=a["mean"], std=a["std"], threshold=a["threshold"])
        rows.append({"name": name, "category": "algorithmic", "description": description,
                     "input": data, "expected": exp})
    for name, description, data in invalid():
        if A.solve(data)["status"] != "INVALID_INPUT" or B.solve(data)["status"] != "INVALID_INPUT":
            problems.append(f"{name}: references do not return INVALID_INPUT")
        rows.append({"name": name, "category": "invalid_input", "description": description,
                     "input": data, "expected": {"status": "INVALID_INPUT"}})
    by = {r["name"]: r for r in rows}
    design = [
        ("order_and_units", dict(reverse=True), "reversed order"),
        ("order_and_units", dict(linear=True), "linear ratio"),
        ("small_sample", dict(sample=True), "sample sigma"),
        ("stats_include_masked_jrc", dict(domain_known=True), "statistics only on known non-permanent pixels"),
    ]
    for name, kw, label in design:
        if variant(by[name]["input"], **kw) == by[name]["expected"]["flood"]:
            problems.append(f"design: {name} does not catch {label}")
    zv = by["zero_variance_equality"]["expected"]
    if zv["std"] != 0 or zv["flood"] != [0, 0, 0, 0]:
        problems.append("design: zero_variance_equality must give std 0 and no flood")
    pa = by["permanent_and_unknown"]["expected"]["flood"]
    if pa[0] != 0 or pa[1] is not None:
        problems.append("design: permanent_and_unknown codes")
    if problems:
        print("PROBLEMS:\n" + "\n".join(problems))
        sys.exit(1)
    out = {"task_id": "L1_change_detection", "contract": "change_detection",
           "tolerance": {"relative": 1e-9},
           "verified_by": ["reference_a_numpy.py", "reference_b_python.py"], "fixtures": rows}
    (HERE / "hidden_tests.json").write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    for r in rows:
        e = r["expected"]
        fl = e.get("flood") or []
        print(f"{r['name']:<26} {e['status']:<16} n={e.get('n')} T={e.get('threshold')} "
              f"flood1={sum(1 for v in fl if v == 1)} null={sum(1 for v in fl if v is None)}")
    print(f"OK: {len(rows)} fixtures written; references A and B agree.")


if __name__ == "__main__":
    main()
