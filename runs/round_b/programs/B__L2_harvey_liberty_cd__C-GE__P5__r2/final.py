import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


class _CDResult(dict):
    def _as_tuple(self):
        return (self["status"], self["mean"], self["std"], self["threshold"])

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self._as_tuple()[key]
        return super().__getitem__(key)


def cd_threshold(n, sum_d, sum_d2, k):
    if isinstance(n, bool) or not isinstance(n, int):
        n = int(n)
    if n <= 0:
        return _CDResult(
            {
                "status": "NO_VALID_PIXELS",
                "mean": None,
                "std": None,
                "threshold": None,
            }
        )
    sum_d_f = float(sum_d)
    sum_d2_f = float(sum_d2)
    k_f = float(k)
    mean = sum_d_f / n
    var = sum_d2_f / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k_f * std
    return _CDResult(
        {
            "status": "OK",
            "mean": float(mean),
            "std": float(std),
            "threshold": float(threshold),
        }
    )


def region(cfg):
    tr = cfg["window_transform"]
    width = int(cfg["width"])
    height = int(cfg["height"])
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    return ee.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    d = post.subtract(pre).rename("d")
    d2 = d.multiply(d).toDouble().rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True
    )
    raw = (
        ee.Image.cat([d, d2])
        .reduceRegion(
            reducer=reducer,
            geometry=region(cfg),
            crs=cfg["crs"],
            crsTransform=cfg["window_transform"],
            maxPixels=int(cfg.get("max_pixels", 100000000)),
            tileScale=int(cfg.get("tile_scale", 4)),
            bestEffort=False,
        )
        .getInfo()
    )

    n = int(raw.get("d_count") or 0)
    sum_d = float(raw.get("d_sum") or 0.0) if n > 0 else 0
    sum_d2 = float(raw.get("d2_sum") or 0.0) if n > 0 else 0
    k = float(cfg.get("k", 1.5))

    cd_res = cd_threshold(n, sum_d, sum_d2, k)
    status = cd_res["status"]
    mean = cd_res["mean"]
    std = cd_res["std"]
    threshold = cd_res["threshold"]

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if status == "OK" and threshold is not None:
        flood = d.lt(threshold).And(permanent.Not()).updateMask(known).updateMask(county)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    flood_receipt = rio.save_raster(flood, "flood")
    if status == "OK" and flood_receipt.get("status") != "completed":
        raise RuntimeError("flood export did not complete")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d) if n > 0 else 0,
        "sum_d2": float(sum_d2) if n > 0 else 0,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": {
            "flood": flood_receipt,
        },
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
