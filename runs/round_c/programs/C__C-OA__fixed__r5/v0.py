#!/usr/bin/env python3
"""Map new radar-dark inundation using matched Sentinel-1 observations."""

import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede all Earth Engine calls.
    inputs = runner_io_open.get_inputs()
    county = inputs["county_mask"]

    post_raw = ee.Image(task["post_id"])
    pre_raw = ee.Image(task["pre_id"])

    transform = task["window_transform"]
    width, height = task["width"], task["height"]

    def coordinate(col, row):
        return [
            transform[0] * col + transform[1] * row + transform[2],
            transform[3] * col + transform[4] * row + transform[5],
        ]

    region = ee.Geometry.Polygon(
        [[
            coordinate(0, 0),
            coordinate(width, 0),
            coordinate(width, height),
            coordinate(0, height),
            coordinate(0, 0),
        ]],
        proj=task["crs"],
        geodesic=False,
    )

    kernel = ee.Kernel.square(radius=1, units="pixels", normalize=True)

    def smooth_radar(image):
        image = ee.Image(image)
        db = image.select(["VV", "VH"])
        valid = (
            image.select("angle").gt(29)
            .And(image.select("angle").lt(47))
            .And(db.select("VV").gt(-45))
            .And(db.select("VH").gt(-50))
        )
        db = db.updateMask(valid)

        # Average radar power rather than logarithmic backscatter.
        power = ee.Image.constant(10).pow(db.divide(10))
        filtered = power.reduceNeighborhood(
            reducer=ee.Reducer.mean(),
            kernel=kernel,
            skipMasked=True,
        )
        return (
            filtered.log10().multiply(10)
            .rename(["VV", "VH"])
            .copyProperties(image, ["system:time_start"])
        )

    # Same relative orbit and look direction avoid viewing-geometry changes.
    history = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate("2017-06-01", "2017-08-24")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq(
            "relativeOrbitNumber_start",
            post_raw.get("relativeOrbitNumber_start"),
        ))
        .filter(ee.Filter.eq(
            "orbitProperties_pass", post_raw.get("orbitProperties_pass")
        ))
        .filter(ee.Filter.listContains(
            "transmitterReceiverPolarisation", "VV"
        ))
        .filter(ee.Filter.listContains(
            "transmitterReceiverPolarisation", "VH"
        ))
        .sort("system:time_start", False)
        .limit(8)
    )

    pre = smooth_radar(pre_raw)
    post = smooth_radar(post_raw)
    # Including the supplied pre-scene also makes the reference well-defined
    # if the collection query happens to return no other acquisitions.
    historical_median = (
        history.map(smooth_radar)
        .merge(ee.ImageCollection.fromImages([pre]))
        .median()
        .select(["VV", "VH"])
    )
    reference = pre.multiply(0.6).add(historical_median.multiply(0.4))

    vv = post.select("VV")
    vh = post.select("VH")
    drop_vv = reference.select("VV").subtract(vv)
    drop_vh = reference.select("VH").subtract(vh)

    # Exclude water evident before the event. Use both the immediate pre-scene
    # and the multi-date reference to reduce wind-induced changes over lakes.
    pre_water = (
        pre.select("VV").lt(-16)
        .And(pre.select("VH").lt(-22))
        .And(historical_median.select("VV").lt(-15))
    )
    stable_water = (
        historical_median.select("VV").lt(-17)
        .And(historical_median.select("VH").lt(-23))
    )
    very_dark_pre = (
        pre.select("VV").lt(-19)
        .And(pre.select("VH").lt(-23))
    )
    existing_water = pre_water.Or(stable_water).Or(very_dark_pre)

    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    slope = ee.Terrain.slope(dem)
    hand = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").unmask(0)

    # High-confidence open-water darkening.
    dark_water = (
        vv.lt(-16)
        .And(vh.lt(-22))
        .And(
            drop_vv.gt(2)
            .Or(drop_vh.gt(2).And(drop_vv.gt(1)))
        )
        .And(hand.lt(30))
    )

    # Less radar-dark inundation requires stronger evidence of change and a
    # lower position relative to the drainage network.
    moderate_water = (
        vv.lt(-14)
        .And(vh.lt(-20))
        .And(drop_vv.gt(3))
        .And(drop_vh.gt(2))
        .And(hand.lt(15))
    )
    strong_change = (
        vv.lt(-12.5)
        .And(vh.lt(-18))
        .And(drop_vv.gt(5))
        .And(drop_vh.gt(3.5))
        .And(hand.lt(25))
    )

    candidate = (
        dark_water.Or(moderate_water).Or(strong_change)
        .And(existing_water.Not())
        .And(slope.lt(5))
        .unmask(0)
        .clip(region.buffer(200))
        .reproject(crs=task["crs"], crsTransform=transform)
    )

    # Remove isolated radar speckle, preserving coherent narrow flood patches.
    components = candidate.selfMask().connectedPixelCount(
        maxSize=64, eightConnected=True
    )
    flood = (
        candidate.And(components.unmask(0).gte(8))
        .unmask(0)
        .rename("flood")
        .toUint8()
        .updateMask(county)
    )

    receipt = runner_io_open.save_raster(flood, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": (
                "Dual-polarization Sentinel-1 darkening and change detection, "
                "with terrain screening and connected-component filtering."
            ),
            "datasets": (
                "COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; "
                "MERIT/Hydro/v1_0_1; supplied county mask."
            ),
            "scenes": (
                f"Post: {task['post_id']}; immediate pre: {task['pre_id']}; "
                "reference also uses up to eight latest matching-relative-orbit "
                "IW VV/VH acquisitions from 2017-06-01 through 2017-08-23. "
                "All acquisitions precede the allowed cutoff."
            ),
            "assumptions": (
                "New inundation generally lowers VV and VH backscatter. "
                "Three-by-three linear-power averaging reduces speckle. "
                "The reference weights the immediate pre-scene by 0.6 and a "
                "multi-date pre-event median by 0.4. Pre-existing water is "
                "excluded using low pre-event VV/VH returns in the immediate "
                "pre-scene and historical median; it is not labeled flood. "
                "Weaker detections require low height above drainage."
            ),
            "limitations": (
                "Radar-darkening detection can miss water beneath buildings, "
                "dense vegetation, or rough water surfaces. Wind changes, "
                "agricultural changes, and residual speckle can cause errors. "
                "Terrain data are coarser than the output grid. No explicit "
                "urban double-bounce inundation classification is attempted."
            ),
        },
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
