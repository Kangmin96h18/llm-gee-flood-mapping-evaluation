#!/usr/bin/env python3
"""Map newly inundated land using permitted Sentinel-1 observations."""

import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede all Earth Engine operations.
    inputs = runner_io_open.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(task["pre_id"])
    post = ee.Image(task["post_id"])
    bands = ["VV", "VH"]
    native_projection = post.select("VV").projection()

    transform = task["window_transform"]
    width, height = task["width"], task["height"]
    corners = [
        [
            transform[0] * col + transform[1] * row + transform[2],
            transform[3] * col + transform[4] * row + transform[5],
        ]
        for col, row in [(0, 0), (width, 0), (width, height), (0, height)]
    ]
    window = ee.Geometry.Polygon(
        [corners], proj=task["crs"], geodesic=False
    )
    work_region = window.buffer(1000)

    # Use only earlier observations from the same relative orbit and pass.
    reference_collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(window)
        .filterDate("2017-06-01", "2017-08-24")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(
            ee.Filter.eq(
                "relativeOrbitNumber_start",
                post.get("relativeOrbitNumber_start"),
            )
        )
        .filter(
            ee.Filter.eq(
                "orbitProperties_pass", post.get("orbitProperties_pass")
            )
        )
        .filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
        )
        .filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VH")
        )
        .select(bands)
    )
    reference_collection = ee.ImageCollection(
        ee.Algorithms.If(
            reference_collection.size().gt(0),
            reference_collection,
            ee.ImageCollection.fromImages([pre.select(bands)]),
        )
    )

    def power(image):
        image = ee.Image(image).select(bands)
        return (
            ee.Image.constant(10)
            .pow(image.divide(10))
            .rename(bands)
            .copyProperties(image, ["system:time_start"])
        )

    def smooth_power(image):
        # Average intensity, not logarithmic backscatter.
        return (
            ee.Image(image)
            .focal_mean(radius=20, kernelType="circle", units="meters")
            .log10()
            .multiply(10)
            .rename(bands)
        )

    reference_power = (
        reference_collection.map(power)
        .median()
        .setDefaultProjection(native_projection)
        .clip(work_region)
    )
    reference = smooth_power(reference_power)
    before = smooth_power(power(pre).clip(work_region))
    after = smooth_power(power(post).clip(work_region))

    vv = after.select("VV")
    vh = after.select("VH")
    dvv = vv.subtract(reference.select("VV"))
    dvh = vh.subtract(reference.select("VH"))
    immediate_dvv = vv.subtract(before.select("VV"))
    immediate_dvh = vh.subtract(before.select("VH"))

    def water_like(image):
        v = image.select("VV")
        h = image.select("VH")
        return v.lt(-17).And(h.lt(-23.5)).Or(v.lt(-20))

    # Both a multi-date reference and the immediately preceding scene are used
    # to avoid counting reservoirs, channels, and other antecedent water.
    existing_water = water_like(reference).Or(water_like(before))

    # Dark open inundation, allowing either polarization to carry the change.
    open_water = (
        vv.lt(-16)
        .And(vh.lt(-22))
        .And(dvv.lt(-2).Or(dvh.lt(-2.5)))
    )

    # Larger decreases can indicate partially rough or vegetated inundation
    # whose VV intensity is higher than that of smooth open water.
    strong_change = (
        vv.lt(-14)
        .And(vh.lt(-21.5))
        .And(dvv.lt(-4))
        .And(dvh.lt(-2))
    )
    cross_polarized_change = (
        vv.lt(-13.5)
        .And(vh.lt(-24))
        .And(dvh.lt(-4))
        .And(dvv.lt(-1.5))
    )

    # Require some change relative to the supplied immediate pre-event scene,
    # not merely a difference from the seasonal reference.
    recent_change = immediate_dvv.lt(-1).Or(immediate_dvh.lt(-1.5))

    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    slope = ee.Terrain.slope(dem).resample("bilinear")
    hand = (
        ee.Image("MERIT/Hydro/v1_0_1")
        .select("hnd")
        .resample("bilinear")
    )

    # Terrain is a conservative plausibility screen, not a flood label.
    low_terrain = hand.unmask(0).lt(20)
    very_strong = (
        vv.lt(-17)
        .And(dvv.lt(-5))
        .And(vh.lt(-23))
    )
    plausible_terrain = (
        low_terrain.Or(very_strong.And(hand.unmask(0).lt(35)))
        .And(slope.unmask(0).lt(6))
    )

    detected = (
        open_water.Or(strong_change)
        .Or(cross_polarized_change)
        .And(recent_change)
        .And(existing_water.Not())
        .And(plausible_terrain)
    )

    # Freeze the grid before removing small isolated detections.
    detected = detected.rename("flood").reproject(
        crs=task["crs"], crsTransform=transform
    )
    component_size = detected.selfMask().connectedPixelCount(
        maxSize=64, eightConnected=True
    )
    cleaned = detected.And(component_size.gte(6).unmask(0))

    valid = (
        post.select(bands).mask().reduce(ee.Reducer.min())
        .And(pre.select(bands).mask().reduce(ee.Reducer.min()))
        .And(reference.mask().reduce(ee.Reducer.min()))
        .And(post.select("angle").gt(29))
        .And(post.select("angle").lt(47))
    )

    # Keep classified zeros; only unavailable observations become unknown.
    output = (
        cleaned.unmask(0)
        .rename("flood")
        .toUint8()
        .updateMask(valid)
        .updateMask(county)
        .clip(window)
    )

    receipt = runner_io_open.save_raster(output, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": (
                "Dual-polarization SAR intensity-change detection with "
                "antecedent-water exclusion and terrain screening"
            ),
            "datasets": (
                "COPERNICUS/S1_GRD VV, VH and incidence angle; "
                "NASA/NASADEM_HGT/001 elevation; MERIT/Hydro/v1_0_1 hnd; "
                "supplied county mask"
            ),
            "scenes": (
                "Post-event: " + task["post_id"]
                + "; immediate pre-event: " + task["pre_id"]
                + "; reference: available dual-polarization IW scenes on the "
                "post-event relative orbit and pass from 2017-06-01 through "
                "2017-08-23, with the supplied pre-event scene as fallback."
            ),
            "assumptions": (
                "Flooded open or partly vegetated land becomes darker in VV "
                "and/or VH than its antecedent state. Intensities are spatially "
                "averaged in linear power. Pre-existing water is excluded "
                "where either the seasonal reference or the supplied "
                "immediate pre-event scene has water-like backscatter. "
                "Terrain height above drainage and slope screen implausible "
                "detections; isolated components smaller than six grid "
                "pixels are removed."
            ),
            "limitations": (
                "Fixed backscatter thresholds are approximate. Flooding under "
                "dense canopy and urban double-bounce flooding may be missed. "
                "Wind-roughened water, mixed pixels, seasonal land-surface "
                "changes and terrain-model errors can affect classification. "
                "Antecedent-water exclusion can omit newly expanded water "
                "along mixed shoreline pixels. Missing SAR observations are "
                "marked unknown."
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
