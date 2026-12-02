"""L2 global Kittler pre/post flood workflow (task L2_harvey_w0_ki).

Importing this module performs no Earth Engine initialisation and no main-flow
execution; the workflow runs only under ``if __name__ == "__main__":``.

The module-level pure function ``kittler_split`` performs the Kittler-Illingworth
minimum-error split on a fixed-histogram count vector.  It never calls GEE and
never performs file or network I/O.  The main flow feeds it the actual GEE
reduction results and uses its returned values for thresholding, classification
and result.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


# ---------------------------------------------------------------------------
# Pure function (no GEE, no file/network I/O)
# ---------------------------------------------------------------------------

def kittler_split(counts, bin_edges, threshold_range):
    """Kittler-Illingworth minimum-error split of a fixed histogram.

    Parameters
    ----------
    counts : sequence of B finite nonnegative numbers (fractional allowed).
    bin_edges : sequence of B+1 strictly increasing finite bin edges.
    threshold_range : inclusive [lo, hi]; only splits s with
        lo <= bin_edges[s + 1] <= hi are candidates.

    Returns
    -------
    dict with exactly the keys ``status``, ``split_index``, ``threshold`` and
    ``criterion``.  ``OK`` carries the selected zero-based split index (last bin
    of class 0), the boundary ``bin_edges[s + 1]`` and the objective J at that
    split.  ``NO_VALID_SPLIT`` carries nulls for the three numerical fields.
    """
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    B = len(c)

    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 values")
    if any((not math.isfinite(v)) or v < 0.0 for v in c):
        raise ValueError("counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in e):
        raise ValueError("bin_edges must be finite")
    if any(e[i + 1] <= e[i] for i in range(B)):
        raise ValueError("bin_edges must be strictly increasing")
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("threshold_range must be finite")

    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    total = math.fsum(c)
    if not (total > 0.0):
        return no_split

    centers = [(e[i] + e[i + 1]) / 2.0 for i in range(B)]

    # Prefix sums of counts and of positive-count bin numbers.
    pref_n = [0.0] * (B + 1)
    pref_pos = [0] * (B + 1)
    for i in range(B):
        pref_n[i + 1] = pref_n[i] + c[i]
        pref_pos[i + 1] = pref_pos[i] + (1 if c[i] > 0.0 else 0)

    candidates = []
    for s in range(B - 1):
        edge = e[s + 1]
        if not (lo <= edge <= hi):
            continue
        n0 = pref_n[s + 1]
        n1 = total - n0
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue
        # Zero variance exactly when fewer than two bins of the class carry a
        # positive count; apply this combinatorial rule directly.
        pos0 = pref_pos[s + 1]
        pos1 = pref_pos[B] - pref_pos[s + 1]
        if pos0 < 2 or pos1 < 2:
            continue
        m0 = math.fsum(c[i] * centers[i] for i in range(s + 1)) / n0
        m1 = math.fsum(c[i] * centers[i] for i in range(s + 1, B)) / n1
        # Population variance (no sample-variance correction), two-pass.
        v0 = math.fsum(c[i] * (centers[i] - m0) ** 2 for i in range(s + 1)) / n0
        v1 = math.fsum(c[i] * (centers[i] - m1) ** 2 for i in range(s + 1, B)) / n1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(j):
            continue
        candidates.append((s, j))

    if not candidates:
        return no_split

    j_min = min(j for (s, j) in candidates)
    for s, j in candidates:  # candidates are in increasing split order
        if j <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(e[s + 1]),
                "criterion": float(j),
            }
    return no_split


# ---------------------------------------------------------------------------
# Main-flow helpers (used only inside main(); no GEE calls at import time)
# ---------------------------------------------------------------------------

def _parse_fixed_histogram(raw, hmin, hmax, nbins):
    """Convert a fixedHistogram reduction result into ``nbins`` integer counts.

    Missing/null/empty reduction results give all-zero counts.  A malformed
    non-empty histogram raises ValueError.
    """
    counts = [0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return counts
    width = (hmax - hmin) / nbins
    seen = [False] * nbins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry: %r" % (entry,))
        left = float(entry[0])
        count = float(entry[1])
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram entry: %r" % (entry,))
        idx = int(round((left - hmin) / width))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram bin outside the fixed grid: %r" % (entry,))
        if abs(left - (hmin + idx * width)) > 1e-6:
            raise ValueError("histogram bin edge off the fixed grid: %r" % (entry,))
        if seen[idx]:
            raise ValueError("duplicate histogram bin: %r" % (entry,))
        seen[idx] = True
        counts[idx] = int(round(count))
    return counts


def _window_rectangle(task):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    sx, shx, tx, shy, sy, ty = (float(v) for v in task["window_transform"])
    w = int(task["width"])
    h = int(task["height"])
    xs = (tx, tx + sx * w, tx + shx * h, tx + sx * w + shx * h)
    ys = (ty, ty + shy * w, ty + sy * h, ty + shy * w + sy * h)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )


def _reduction_kwargs(task, geometry):
    return {
        "geometry": geometry,
        "crs": task["crs"],
        "crsTransform": task["window_transform"],
        "maxPixels": int(task["max_pixels"]),
        "tileScale": int(task["tile_scale"]),
        "bestEffort": False,
    }


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Required first Earth Engine interaction: helper initialises the project.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    hist = task["histogram"]
    hmin = hist["min"]
    hmax = hist["max"]
    nbins = hist["bins"]
    hmin_f = float(hmin)
    hmax_f = float(hmax)
    nbins_i = int(nbins)
    edges = [hmin_f + i * (hmax_f - hmin_f) / nbins_i for i in range(nbins_i + 1)]
    threshold_range = task["threshold_range"]

    rect = _window_rectangle(task)
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    kwargs = _reduction_kwargs(task, rect)

    # Fully masked single-band placeholder for dates/outputs without a result.
    masked_out = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    records = {}
    waters = {}
    for date in ("pre", "post"):
        vv = ee.Image(task[date + "_id"]).select("VV")
        vv_county = vv.updateMask(county)  # county AND original VV observation mask
        reduction = vv_county.reduceRegion(reducer=reducer, **kwargs).getInfo()
        raw = reduction.get("VV") if isinstance(reduction, dict) else None
        counts = _parse_fixed_histogram(raw, hmin_f, hmax_f, nbins_i)
        split = kittler_split(counts, edges, threshold_range)
        records[date] = {
            "status": split["status"],
            "split_index": split["split_index"],
            "threshold": split["threshold"],
            "criterion": split["criterion"],
            "histogram_counts": counts,
        }
        if split["status"] == "OK":
            # water = VV < threshold (equality is non-water), defined on every
            # county pixel that is valid for this date.
            waters[date] = vv_county.lt(split["threshold"])
        else:
            waters[date] = masked_out

    both_ok = records["pre"]["status"] == "OK" and records["post"]["status"] == "OK"
    if both_ok:
        # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
        known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
                 .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
        # Permanent water: waterClass == 3.
        permanent = waterclass.eq(3).unmask(0)
        # Flood = post_water AND NOT pre_water AND NOT permanent, defined only
        # where county, both VV observations and JRC known (both thresholds OK).
        flood = (waters["post"].And(waters["pre"].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = masked_out

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_completed = all(
        isinstance(outputs[name], dict) and outputs[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )
    status = "OK" if (both_ok and exports_completed) else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status": status,
        "pre": records["pre"],
        "post": records["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", task["task_id"], status,
          "| pre:", records["pre"]["status"], records["pre"]["split_index"],
          records["pre"]["threshold"], records["pre"]["criterion"],
          "| post:", records["post"]["status"], records["post"]["split_index"],
          records["post"]["threshold"], records["post"]["criterion"])


if __name__ == "__main__":
    main()