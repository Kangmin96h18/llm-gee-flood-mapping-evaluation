#!/usr/bin/env python3
"""Map newly inundated land using permitted Sentinel-1 observations."""
import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This call initializes Earth Engine and must precede all other EE calls.
    inputs = runner_io_open.get_inputs()
    county = inputs["county_mask"]

    transform = task["window_transform"]
    width, height = task["width"], task["height"]

    def grid_point(col, row):
        return [
            transform[0] * col + transform[1] * row + transform[2],
            transform[3] * col + transform[4] * row + transform[5],
        ]

    corners = [
        grid_point(0, 0),
        grid_point(width, 0),
        grid_point(width, height),
        grid_point(0, height),
        grid_point(0, 0),
    ]
    region = ee.Geometry.Polygon(
        [corners], proj=task["crs"], geodesic=False
    ).buffer(300)

    post_raw = ee.Image(task["post_id"])
    pre_raw = ee.Image(task["pre_id"])

    # Keep the viewing geometry fixed. The temporal collection ends before
    # the event, not merely before the post-event acquisition.
    history = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate("2017-07-01", "2017-08-24")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(
            ee.Filter.eq(
                "relativeOrbitNumber_start",
                post_raw.get("relativeOrbitNumber_start"),
            )
        )
        .filter(
            ee.Filter.eq(
                "orbitProperties_pass",
                post_raw.get("orbitProperties_pass"),
            )
        )
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
        .limit(6)
    )

    def smooth_scene(image):
        image = ee.Image(image)
        db = image.select(["VV", "VH"]).clip(region)
        valid = (
            image.select("angle").gt(29)
            .And(image.select("angle").lt(46))
            .And(image.select("VV").gt(-40))
            .And(image.select("VH").gt(-45))
        )
        # Average intensities rather than logarithmic backscatter.
        power = ee.Image.constant(10).pow(db.divide(10)).updateMask(valid)
        smooth = power.focal_mean(
            radius=20, kernelType="circle", units="meters", iterations=1
        )
        return (
            smooth.max(1e-8).log10().multiply(10)
            .rename(["VV", "VH"])
            .updateMask(valid)
            .copyProperties(image, ["system:time_start"])
        )

    smoothed_history = history.map(smooth_scene)
    baseline = smoothed_history.median()
    post = smooth_scene(post_raw)
    pre = smooth_scene(pre_raw)

    vv = post.select("VV")
    vh = post.select("VH")
    vv_drop = baseline.select("VV").subtract(vv)
    vh_drop = baseline.select("VH").subtract(vh)
    immediate_drop = pre.select("VV").subtract(vv)

    def water_observation(image):
        image = ee.Image(image)
        return (
            image.select("VV").lt(-17)
            .And(image.select("VH").lt(-23))
            .rename("water")
        )

    water_frequency = smoothed_history.map(water_observation).mean()
    persistent_water = (
        water_frequency.gte(0.6)
        .Or(
            baseline.select("VV").lt(-18)
            .And(baseline.select("VH").lt(-24))
        )
    )

    # Three complementary tests: ordinary darkening, exceptionally dark
    # new water, and corroborated dual-polarization darkening.
    ordinary = (
        vv.lt(-16)
        .And(vv_drop.gt(2.5))
        .And(immediate_drop.gt(1.0))
    )
    very_dark = vv.lt(-19).And(vv_drop.gt(1.8))
    dual_pol = (
        vv.lt(-13.5)
        .And(vh.lt(-23))
        .And(vv_drop.gt(1.8))
        .And(vh_drop.gt(3.0))
        .And(immediate_drop.gt(1.0))
    )

    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    slope = ee.Terrain.slope(dem)

    candidate = (
        ordinary.Or(very_dark).Or(dual_pol)
        .And(persistent_water.Not())
        .And(slope.lt(5))
        .rename("flood")
    )

    valid = (
        post.mask().reduce(ee.Reducer.min())
        .And(baseline.mask().reduce(ee.Reducer.min()))
        .And(pre.mask().reduce(ee.Reducer.min()))
        .And(dem.mask())
        .And(county)
    )

    # Explicitly evaluate small-object removal on the requested 10 m grid.
    candidate = (
        candidate.unmask(0)
        .updateMask(valid)
        .reproject(crs=task["crs"], crsTransform=transform)
    )
    majority = candidate.focal_mode(
        radius=10, kernelType="circle", units="meters", iterations=1
    )
    components = majority.selfMask().connectedPixelCount(
        maxSize=128, eightConnected=True
    )
    flood = (
        majority.And(components.unmask(0).gte(8))
        .unmask(0)
        .updateMask(valid)
        .rename("flood")
        .toUint8()
    )

    receipt = runner_io_open.save_raster(flood, "flood")
    result = {
        "status": "OK",
        "method": {
            "family": "Same-orbit multitemporal SAR darkening with dual-polarization water tests",
            "datasets": "COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; supplied county mask",
            "scenes": (
                "Post-event: " + task["post_id"]
                + "; immediate pre-event: " + task["pre_id"]
                + "; baseline: up to six most recent dual-polarization IW scenes "
                "from 2017-07-01 through 2017-08-23, matching the post-event "
                "relative orbit and orbit direction."
            ),
            "assumptions": (
                "New open inundation generally reduces VV and VH backscatter. "
                "Pre-existing water is excluded using water-like backscatter in "
                "at least 60 percent of baseline observations, or persistently "
                "very low median VV and VH. Remaining flood candidates must also "
                "darken relative to the pre-event baseline. Local intensity "
                "averaging, a slope limit, and small-component removal suppress "
                "speckle and isolated radar shadows."
            ),
            "limitations": (
                "Darkening tests may miss water beneath vegetation or buildings, "
                "including inundation that increases double-bounce scattering. "
                "Wet soil, smooth fields, and changing vegetation may produce "
                "false positives. Small flooded features may be removed. "
                "Persistent-water identification is limited to the available "
                "pre-event radar history; no independent water inventory is used."
            ),
        },
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
