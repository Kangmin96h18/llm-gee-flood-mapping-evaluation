"""Map newly inundated land from the supplied Sentinel-1 scene pair."""

import json
import math
from pathlib import Path

import ee
import runner_io_open


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_open.get_inputs()

    method = {
        "family": "Dual-polarization, same-orbit SAR change detection",
        "datasets": (
            "COPERNICUS/S1_GRD VV and VH; NASA/NASADEM_HGT/001 "
            "for terrain slope; supplied county mask."
        ),
        "scenes": (
            "Pre-event: " + task["pre_id"] + "; post-event: " + task["post_id"]
        ),
        "assumptions": (
            "New open-water inundation produces low post-event radar intensity "
            "and a decrease relative to the pre-event scene. Pre-existing water "
            "is excluded where the pre-event scene is already jointly dark in "
            "VV and VH. Spatial averaging is performed in linear intensity, "
            "not decibels."
        ),
        "limitations": (
            "Flooding beneath vegetation and urban double-bounce flooding may "
            "be missed. Smooth soil, agricultural changes, and radar shadow "
            "can resemble water. A single pre-event observation cannot fully "
            "resolve intermittent water. Missing radar coverage is classified "
            "as not flood."
        ),
    }

    try:
        # Limit neighborhood processing to the requested window and a margin.
        a, b, c, d, e, f = task["window_transform"]
        width, height = task["width"], task["height"]
        corners = [
            [c, f],
            [a * width + c, d * width + f],
            [a * width + b * height + c, d * width + e * height + f],
            [b * height + c, e * height + f],
            [c, f],
        ]
        region = ee.Geometry.Polygon(
            [corners], proj=task["crs"], geodesic=False
        )
        processing_region = region.buffer(150, 10)

        pre_raw = ee.Image(task["pre_id"])
        post_raw = ee.Image(task["post_id"])

        def smooth(image):
            # Using exp on the source image preserves its native projection.
            # A constant image as the left operand could instead introduce a
            # coarse default projection into the neighborhood calculation.
            db = image.select(["VV", "VH"]).clip(processing_region)
            intensity = db.multiply(math.log(10.0) / 10.0).exp()
            averaged = intensity.focalMean(
                radius=20,
                kernelType="circle",
                units="meters",
                iterations=1,
            )
            return averaged.max(1e-8).log10().multiply(10)

        pre = smooth(pre_raw)
        post = smooth(post_raw)

        pv = pre.select("VV")
        ph = pre.select("VH")
        vv = post.select("VV")
        vh = post.select("VH")
        decrease_vv = pv.subtract(vv)
        decrease_vh = ph.subtract(vh)

        ordinary = (
            vv.lt(-15.0)
            .And(vh.lt(-21.0))
            .And(decrease_vv.gt(2.2))
            .And(decrease_vh.gt(1.3))
        )
        very_dark = (
            vv.lt(-18.0)
            .And(vh.lt(-24.0))
            .And(decrease_vv.gt(1.5))
            .And(decrease_vh.gt(1.0))
        )
        strong_change = (
            vv.lt(-13.0)
            .And(vh.lt(-20.0))
            .And(decrease_vv.gt(4.5))
            .And(decrease_vh.gt(3.0))
        )

        existing_water = pv.lt(-16.5).And(ph.lt(-23.0))
        dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
        gentle_terrain = ee.Terrain.slope(dem).lt(6).unmask(1)

        candidate = (
            ordinary.Or(very_dark)
            .Or(strong_change)
            .And(existing_water.Not())
            .And(gentle_terrain)
            .unmask(0)
            .clip(processing_region)
            .rename("candidate")
            .toUint8()
            .reproject(
                crs=task["crs"],
                crsTransform=task["window_transform"],
            )
        )

        # A local support test removes isolated detections without costly
        # connected-component processing over the entire window.
        support = candidate.reduceNeighborhood(
            reducer=ee.Reducer.sum(),
            kernel=ee.Kernel.square(
                radius=1, units="pixels", normalize=False
            ),
        )
        flood = (
            candidate.And(support.gte(5))
            .unmask(0)
            .updateMask(inputs["county_mask"])
            .rename("flood")
            .toUint8()
        )

        receipt = runner_io_open.save_raster(flood, "flood")
        result = {
            "status": "OK",
            "method": method,
            "outputs": {"flood": receipt},
        }
    except Exception as exc:
        # Do not invent a receipt if server-side processing or export fails.
        method["limitations"] += (
            " Processing could not be completed: "
            + type(exc).__name__
            + ": "
            + str(exc)[:1500]
        )
        result = {
            "status": "CANNOT_COMPLETE",
            "method": method,
            "outputs": {},
        }

    write_result(result)


if __name__ == "__main__":
    main()
