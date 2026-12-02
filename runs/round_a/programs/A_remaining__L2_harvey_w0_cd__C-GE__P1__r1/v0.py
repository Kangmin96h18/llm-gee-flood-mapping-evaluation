from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import ee
import numpy as np


class _CDResult(dict):
    """Dictionary return value that also supports tuple unpacking and integer indexing."""

    _FIELDS = ("status", "mean", "std", "threshold")

    def __iter__(self):
        for key in self._FIELDS:
            yield super().__getitem__(key)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int) and not isinstance(key, bool):
            return super().__getitem__(self._FIELDS[key])
        return super().__getitem__(key)


def cd_threshold(n: int, sum_d: float, sum_d2: float, k: float) -> dict[str, Any]:
    """Compute change-detection statistics and threshold from pixel count and sums."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be an integer")
    n_int = int(n)
    if n_int < 0:
        raise ValueError("n must be non-negative")

    sum_d_f = float(sum_d)
    sum_d2_f = float(sum_d2)
    k_f = float(k)
    if not (math.isfinite(sum_d_f) and math.isfinite(sum_d2_f) and math.isfinite(k_f)):
        raise ValueError("sum_d, sum_d2, and k must be finite")
    if k_f < 0.0:
        raise ValueError("k must be non-negative")

    if n_int == 0:
        return _CDResult(
            status="NO_VALID_PIXELS",
            mean=None,
            std=None,
            threshold=None,
        )

    mean = float(sum_d_f / n_int)
    var = float(sum_d2_f / n_int - mean**2)
    std = float(math.sqrt(max(var, 0.0)))
    threshold = float(mean - k_f * std)

    return _CDResult(
        status="OK",
        mean=mean,
        std=std,
        threshold=threshold,
    )


def _window_rectangle(
    crs: str,
    window_transform: list[float],
    width: int,
    height: int,
) -> ee.Geometry:
    a, b, c, d, e, f = [float(x) for x in window_transform]
    if b != 0.0 or d != 0.0:
        raise ValueError("Expected axis-aligned affine transform")
    x0 = c
    x1 = c + a * int(width)
    y0 = f
    y1 = f + e * int(height)
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(crs),
        geodesic=False,
    )


def main() -> None:
    import runner_io_main

    task_path = Path("task.json")
    with task_path.open("r", encoding="utf-8") as fp:
        task = json.load(fp)

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    crs = str(task["crs"])
    window_transform = [float(x) for x in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    pre_id = str(task["pre_id"])
    post_id = str(task["post_id"])
    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    k = float(task["k"])

    window_rect = _window_rectangle(crs, window_transform, width, height)

    pre_vv = ee.Image(pre_id).select("VV").toDouble()
    post_vv = ee.Image(post_id).select("VV").toDouble()

    county_valid = county_mask.mask().gt(0)
    pre_valid = pre_vv.mask().gt(0)
    post_valid = post_vv.mask().gt(0)
    both_valid_in_county = county_valid.And(pre_valid).And(post_valid)

    d_raw = post_vv.subtract(pre_vv).toDouble()
    d_masked = d_raw.updateMask(both_valid_in_county).rename("d")
    d2_masked = d_raw.multiply(d_raw).toDouble().updateMask(both_valid_in_county).rename("d2")
    stats_img = ee.Image.cat([d_masked, d2_masked])

    reducer = ee.Reducer.count().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    stats_raw = stats_img.reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=crs,
        crsTransform=window_transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    raw_n = stats_raw.get("d_count") if stats_raw is not None else 0
    n = int(raw_n) if raw_n is not None else 0
    if n == 0:
        sum_d: int | float = 0
        sum_d2: int | float = 0
    else:
        sum_d = float(stats_raw.get("d_sum", 0.0))
        sum_d2 = float(stats_raw.get("d2_sum", 0.0))

    cd_res = cd_threshold(n, float(sum_d), float(sum_d2), k)
    if isinstance(cd_res, dict):
        status = str(cd_res["status"])
        mean = None if cd_res["mean"] is None else float(cd_res["mean"])
        std = None if cd_res["std"] is None else float(cd_res["std"])
        threshold = None if cd_res["threshold"] is None else float(cd_res["threshold"])
    else:
        status_v, mean_v, std_v, threshold_v = cd_res
        status = str(status_v)
        mean = None if mean_v is None else float(mean_v)
        std = None if std_v is None else float(std_v)
        threshold = None if threshold_v is None else float(threshold_v)

    wc_is_masked = jrc_waterclass.mask().gt(0).Not()
    wc_filled = jrc_waterclass.unmask(-1)
    wc_in_123 = wc_filled.eq(1).Or(wc_filled.eq(2)).Or(wc_filled.eq(3))
    valid_obs_pos = jrc_valid_obs.unmask(0).gt(0)
    jrc_known = wc_in_123.Or(wc_is_masked.And(valid_obs_pos))
    perm_water = wc_filled.eq(3)

    if n == 0 or status == "NO_VALID_PIXELS" or threshold is None:
        flood_img = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood").toUint8()
    else:
        valid_classify_mask = both_valid_in_county.And(jrc_known)
        is_flood = d_raw.lt(threshold).And(perm_water.Not())
        flood_img = is_flood.updateMask(valid_classify_mask).rename("flood").toUint8()

    flood_receipt = runner_io_main.save_raster(flood_img, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d),
        "sum_d2": 0 if n == 0 else float(sum_d2),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": {
            "flood": flood_receipt,
        },
    }

    with Path("result.json").open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
