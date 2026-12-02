"""Build hidden_tests.json for L1_bmax_otsu and cross-check two independent references.

Run from the repository root:  python evaluator_only/L1_bmax_otsu/make_hidden_tests.py
The script fails loudly if references A and B disagree on any fixture, or if a fixture
designed to test one rule does not actually separate the right and wrong behaviour.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILE = 512 * 512


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A, B = _load("reference_a_numpy"), _load("reference_b_python")


def linspace(lo, hi, n_bins):
    step = (hi - lo) / n_bins
    return [lo + i * step for i in range(n_bins)] + [hi]


E256 = linspace(-40.0, 10.0, 256)
RANGE = [-30.0, -5.0]


def mix(components, n_pixels, edges=E256):
    """Deterministic integer histogram from a Gaussian mixture (weights sum to 1)."""
    dens = []
    for lo, hi in zip(edges, edges[1:]):
        x = (lo + hi) / 2
        dens.append(sum(w * math.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
                        for w, m, sd in components) * (hi - lo))
    return [float(round(d * n_pixels)) for d in dens]


def tile(components, valid=TILE, edges=E256):
    return {"counts": mix(components, valid * 0.98, edges), "valid_pixels": valid, "tile_pixels": TILE}


LAND = [(1.0, -9.0, 3.0)]
URBAN = [(1.0, -6.0, 2.5)]


def water(w, m_w=-20.0, sd_w=2.0, m_l=-9.0, sd_l=3.0):
    return [(w, m_w, sd_w), (1 - w, m_l, sd_l)]


def case(tiles, cutoff=0.65, rng=RANGE, edges=E256):
    return {"bin_edges": list(edges), "tiles": tiles, "bmax_cutoff": cutoff, "threshold_range": list(rng)}


def near_cutoff(cutoff=0.65):
    """Two tiles whose Bmax lie just above and just below the cut-off (margin 1e-7..1e-3)."""
    above = below = None
    for k in range(4000):
        w = 0.02 + k * 0.0001
        t = tile(water(w, m_w=-17.0, sd_w=2.5))
        b = A.solve(case([t]))["tile_bmax"][0]
        if b is None:
            continue
        gap = b - cutoff
        if 1e-7 < gap < 1e-3 and above is None:
            above = (t, b)
        if -1e-3 < gap < -1e-7 and below is None:
            below = (t, b)
        if above and below:
            return above, below
    raise RuntimeError("near-cutoff tiles not found")


def fixtures():
    items = []
    ordinary = [tile(water(0.30)), tile(water(0.12)), tile(LAND), tile(URBAN),
                tile(water(0.45, m_w=-22.0)), tile(LAND), tile(water(0.05)), tile(URBAN)]
    items.append(("ordinary_8_tiles", "mixed water, land and urban tiles", case(ordinary)))
    items.append(("ineligible_bimodal_tile", "a strongly bimodal tile with fewer than half valid pixels is ignored",
                  case([tile(water(0.25)), tile(water(0.40, m_w=-23.0), valid=TILE // 2 - 1), tile(LAND)])))
    items.append(("eligibility_exactly_half", "valid_pixels exactly half of tile_pixels is eligible",
                  case([tile(LAND), tile(water(0.40, m_w=-23.0), valid=TILE // 2)])))
    (t_up, b_up), (t_dn, b_dn) = near_cutoff()
    items.append(("bmax_just_above_cutoff", f"one tile with Bmax {b_up:.7f} (selected)",
                  case([t_up, tile(LAND)])))
    items.append(("bmax_just_below_cutoff", f"one tile with Bmax {b_dn:.7f} (not selected)",
                  case([t_dn, tile(water(0.35))])))
    items.append(("cutoff_not_075", "tiles with Bmax between 0.65 and 0.75 are selected",
                  case([tile(water(0.18, m_w=-18.0, sd_w=2.5)), tile(water(0.20, m_w=-19.0, sd_w=2.5)),
                        tile(LAND)])))
    items.append(("no_bimodal_tile", "only unimodal tiles; status NO_BIMODAL_TILE",
                  case([tile(LAND), tile(URBAN), tile([(1.0, -12.0, 3.5)])])))
    single = {"counts": [0.0] * 120 + [5000.0] + [0.0] * 135, "valid_pixels": TILE, "tile_pixels": TILE}
    empty = {"counts": [0.0] * 256, "valid_pixels": TILE, "tile_pixels": TILE}
    items.append(("degenerate_tiles", "an all-zero tile and a single-bin tile have undefined Bmax",
                  case([single, empty, tile(water(0.30))])))
    one_side = {"counts": [0.0] * 200 + [100.0, 300.0, 50.0] + [0.0] * 53, "valid_pixels": TILE, "tile_pixels": TILE}
    items.append(("no_candidate_in_range", "a tile whose mass lies wholly above the range has undefined Bmax",
                  case([one_side, tile(water(0.30))])))
    items.append(("range_restricts_split", "modes at -39, -34 and -24 dB: the unrestricted Otsu split lies below -30 dB",
                  case([tile([(0.30, -39.0, 0.8), (0.45, -34.0, 0.8), (0.25, -24.0, 1.0)])])))
    items.append(("range_bound_inclusive", "the best split lies exactly on the lower range bound, which is inclusive",
                  case([tile([(0.30, -39.0, 0.8), (0.45, -34.0, 0.8), (0.25, -24.0, 1.0)])], rng=[-29.84375, -5.0])))
    items.append(("narrow_range", "threshold_range [-22, -14] limits the candidates",
                  case([tile(water(0.30)), tile(water(0.20, m_w=-24.0))], rng=[-22.0, -14.0])))
    items.append(("pooled_not_averaged", "selected tiles with different modes; the pooled split differs from averaging",
                  case([tile(water(0.40, m_w=-24.0, sd_w=1.5)), tile(water(0.15, m_w=-16.0, sd_w=1.5, m_l=-6.0)),
                        tile(water(0.30, m_w=-21.0))])))
    items.append(("cutoff_input_0_5", "the cut-off is read from the input (0.5)",
                  case([tile(water(0.04, m_w=-18.0, sd_w=2.5)), tile(LAND)], cutoff=0.5)))
    tie_edges = [0, 1, 2, 3, 4, 5, 6, 7]
    items.append(("exact_tie_pooled", "three equal spikes; six splits tie exactly and the smallest wins",
                  case([{"counts": [5.0, 0, 0, 5.0, 0, 0, 5.0], "valid_pixels": 15, "tile_pixels": 15}],
                       rng=[0.0, 7.0], edges=tie_edges)))
    items.append(("nonuniform_bins", "bins of unequal width",
                  case([{"counts": [40.0, 90.0, 160.0, 120.0, 60.0, 80.0, 210.0, 380.0, 300.0, 150.0, 30.0],
                         "valid_pixels": 2000, "tile_pixels": 2000},
                        {"counts": [5.0, 20.0, 90.0, 60.0, 10.0, 30.0, 300.0, 500.0, 420.0, 200.0, 40.0],
                         "valid_pixels": 2000, "tile_pixels": 2000}],
                       rng=[-25.0, -5.0], edges=[-30, -25, -22, -20, -18, -16, -14, -12, -10, -8, -5, 0])))
    frac = [{"counts": [c * 0.37 + 0.125 for c in t["counts"]], "valid_pixels": t["valid_pixels"],
             "tile_pixels": t["tile_pixels"]} for t in ordinary[:4]]
    items.append(("fractional_counts", "non-integer counts", case(frac)))
    return items


def invalid():
    good = case([tile(water(0.30))])
    rows = []
    bad = json.loads(json.dumps(good)); bad["tiles"][0]["counts"] = bad["tiles"][0]["counts"][:-1]
    rows.append(("invalid_length_mismatch", "a tile has len(counts) != len(bin_edges) - 1", bad))
    bad = json.loads(json.dumps(good)); bad["tiles"][0]["counts"][100] = -1.0
    rows.append(("invalid_negative_count", "a negative count", bad))
    bad = json.loads(json.dumps(good)); bad["tiles"][0]["valid_pixels"] = TILE + 1
    rows.append(("invalid_valid_exceeds_tile", "valid_pixels > tile_pixels", bad))
    return rows


def expected(result):
    exp = {"status": result["status"], "tile_bmax": result["tile_bmax"], "selected_tiles": result["selected_tiles"]}
    if result["status"] == "OK":
        exp.update(split_index=result["split_index"], threshold=result["threshold"], criterion=result["criterion"])
    return exp


def agree(a, b):
    if a["status"] != b["status"] or a["selected_tiles"] != b["selected_tiles"] or a["split_index"] != b["split_index"]:
        return False
    for x, y in zip(a["tile_bmax"] or [], b["tile_bmax"] or []):
        if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-11):
            return False
    if a["status"] == "OK" and abs(a["criterion"] - b["criterion"]) > 1e-11:
        return False
    return True


def main():
    rows, problems = [], []
    for name, description, data in fixtures():
        a, b = A.solve(data), B.solve(data)
        if not agree(a, b):
            problems.append(f"{name}: A={a['status']} {a['selected_tiles']} {a['split_index']} | "
                            f"B={b['status']} {b['selected_tiles']} {b['split_index']}")
        bm = [v for v in (a["tile_bmax"] or []) if v is not None]
        if any(abs(v - data["bmax_cutoff"]) < 1e-7 for v in bm):
            problems.append(f"{name}: a Bmax lies within 1e-7 of the cut-off")
        rows.append({"name": name, "category": "algorithmic", "description": description,
                     "input": data, "expected": expected(a)})
    for name, description, data in invalid():
        if A.solve(data)["status"] != "INVALID_INPUT" or B.solve(data)["status"] != "INVALID_INPUT":
            problems.append(f"{name}: references do not return INVALID_INPUT")
        rows.append({"name": name, "category": "invalid_input", "description": description,
                     "input": data, "expected": {"status": "INVALID_INPUT"}})
    by = {r["name"]: r["expected"] for r in rows}
    # Design checks: each targeted fixture must actually discriminate.
    checks = [
        (by["ineligible_bimodal_tile"]["tile_bmax"][1] is None, "ineligible tile must have null Bmax"),
        (by["eligibility_exactly_half"]["selected_tiles"] == [1], "exactly-half tile must be selected"),
        (by["bmax_just_above_cutoff"]["selected_tiles"] == [0], "just-above tile must be selected"),
        (0 not in by["bmax_just_below_cutoff"]["selected_tiles"], "just-below tile must not be selected"),
        (all(0.65 < v < 0.75 for v in [by["cutoff_not_075"]["tile_bmax"][i] for i in by["cutoff_not_075"]["selected_tiles"]])
         and by["cutoff_not_075"]["selected_tiles"], "cutoff_not_075 needs selected tiles with 0.65 < Bmax < 0.75"),
        (by["no_bimodal_tile"]["status"] == "NO_BIMODAL_TILE", "no_bimodal_tile status"),
        (by["degenerate_tiles"]["tile_bmax"][:2] == [None, None], "degenerate tiles must have null Bmax"),
        (by["no_candidate_in_range"]["tile_bmax"][0] is None, "one-sided tile must have null Bmax"),
        (by["exact_tie_pooled"]["split_index"] == 0, "exact tie must resolve to the smaller split"),
        (0 in by["cutoff_input_0_5"]["selected_tiles"], "cutoff_input_0_5 tile 0 must be selected at 0.5"),
    ]
    rr = by["range_restricts_split"]
    unrestricted = A.solve(dict(next(r for r in rows if r["name"] == "range_restricts_split")["input"],
                                threshold_range=[-1e9, 1e9]))
    checks.append((unrestricted["split_index"] != rr["split_index"], "range fixture must change the split"))
    inc = next(r for r in rows if r["name"] == "range_bound_inclusive")
    excl = A.solve(dict(inc["input"], threshold_range=[-29.84375 + 1e-9, -5.0]))
    checks.append((inc["expected"]["threshold"] == -29.84375 and excl.get("split_index") != inc["expected"]["split_index"],
                   "range_bound_inclusive must select the split on the bound"))
    cv = by["cutoff_input_0_5"]["tile_bmax"][0]
    checks.append((cv is not None and cv <= 0.65, "cutoff_input_0_5 tile must not pass 0.65"))
    for ok, msg in checks:
        if not ok:
            problems.append("design: " + msg)
    if problems:
        print("PROBLEMS:\n" + "\n".join(problems))
        sys.exit(1)
    out = {"task_id": "L1_bmax_otsu", "contract": "bmax_otsu",
           "tolerance": {"tile_bmax": 1e-9, "threshold": 1e-12, "criterion": 1e-9},
           "verified_by": ["reference_a_numpy.py", "reference_b_python.py"], "fixtures": rows}
    (HERE / "hidden_tests.json").write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    for r in rows:
        e = r["expected"]
        bm = e.get("tile_bmax")
        print(f"{r['name']:<28} {e['status']:<16} sel={e.get('selected_tiles')} split={e.get('split_index')} "
              f"bmax={[None if v is None else round(v, 4) for v in bm] if bm else bm}")
    print(f"OK: {len(rows)} fixtures written; references A and B agree.")


if __name__ == "__main__":
    main()
