import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


class _CDResult(dict):
    _KEYS = ("status", "mean", "std", "threshold")

    def __iter__(self):
        for key in self._KEYS:
            yield self[key]

    def __getitem__(self, key):
        if isinstance(key, int) and not isinstance(key, bool):
            return self[self._KEYS[key]]
        return super().__getitem__(key)

    def __eq__(self, other):
        if isinstance(other, tuple):
            return tuple(self[k] for k in self._KEYS) == other
        return super().__eq__(other)


def cd_threshold(n, sum_d, sum_d2, k):
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be an integer >= 0")
    if (
        isinstance(sum_d, bool)
        or isinstance(sum_d2, bool)
        or isinstance(k, bool)
        or not math.isfinite(sum_d)
        or not math.isfinite(sum_d2)
        or not math.isfinite(k)
        or k < 0
    ):
        raise ValueError("sums and k must be finite numbers with k >= 0")
    n = int(n)
    if n == 0:
        return _CDResult(status="NO_VALID_PIXELS", mean=None, std=None, threshold=None)
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    k = float(k)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return _CDResult(status="OK", mean=mean, std=std, threshold=threshold)


def _window_rectangle(cfg):
    tr = cfg["window_transform"]
    width = int(cfg["width"])
    height = int(cfg["height"])
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    xmin, xmax = (left, right) if left <= right else (right, left)
    ymin, ymax = (bottom, top) if bottom <= top else (top, bottom)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    diff = post.subtract(pre).updateMask(county).rename("d")
    diff2 = diff.multiply(diff).toDouble().rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True
    )
    stats = (
        ee.Image.cat([diff, diff2])
        .reduceRegion(
            reducer=reducer,
            geometry=_window_rectangle(cfg),
            crs=cfg["crs"],
            crsTransform=cfg["window_transform"],
            maxPixels=int(cfg.get("max_pixels", 100000000)),
            tileScale=int(cfg.get("tile_scale", 4)),
            bestEffort=False,
        )
        .getInfo()
    )

    raw_n = stats.get("d_count", 0)
    n = int(raw_n) if raw_n is not None else 0
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(stats["d_sum"])
        sum_d2 = float(stats["d2_sum"])

    k = float(cfg["k"])
    cd_res = cd_threshold(n, sum_d, sum_d2, k)
    if isinstance(cd_res, dict):
        status = cd_res["status"]
        mean = cd_res["mean"]
        std = cd_res["std"]
        threshold = cd_res["threshold"]
    else:
        status, mean, std, threshold = cd_res

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if status == "OK" and n > 0 and threshold is not None:
        flood = diff.lt(float(threshold)).And(permanent.Not()).updateMask(known)
    else:
        status = "NO_VALID_PIXELS"
        mean = None
        std = None
        threshold = None
        sum_d = 0
        sum_d2 = 0
        flood = ee.Image(0).updateMask(ee.Image(0))

    flood_receipt = rio.save_raster(flood, "flood")
    if flood_receipt.get("status") != "completed":
        raise RuntimeError("flood export did not complete")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d),
        "sum_d2": 0 if n == 0 else float(sum_d2),
        "mean": None if mean is None else float(mean),
        "std": None if std is None else float(std),
        "threshold": None if threshold is None else float(threshold),
        "outputs": {
            "flood": flood_receipt,
        },
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
