"""Map event-related Sentinel-1 inundation on the supplied output grid."""

import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This initializes Earth Engine and validates the supplied county asset.
    inputs = runner_io_open.get_inputs()
    county = inputs["county_mask"]

    post_raw = ee.Image(task["post_id"])
    pre_raw = ee.Image(task["pre_id"])
    projection = post_raw.select("VV").projection()

    def smooth_backscatter(image):
        """Average intensity, rather than decibels, over a small neighborhood."""
        image = ee.Image(image)
        db = image.select(["VV", "VH"])
        power = ee.Image.constant(10).pow(db.divide(10))
        averaged = power.focalMean(
            radius=20, kernelType="circle", units="meters", iterations=1
        )
        return (
            averaged.max(1e-8)
            .log10()
            .multiply(10)
            .rename(["VV", "VH"])
            .copyProperties(image, ["system:time_start"])
        )

    post = smooth_backscatter(post_raw)
    pre = smooth_backscatter(pre_raw)

    # Use only pre-event observations with the same viewing geometry. The
    # supplied immediate pre-event scene remains the principal reference.
    history_collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(post_raw.geometry())
        .filterDate("2017-05-15T00:00:00Z", "2017-08-24T00:00:00Z")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(
            ee.Filter.eq(
                "relativeOrbitNumber_start",
                post_raw.get("relativeOrbitNumber_start"),
            )
        )
        .filter(
            ee.Filter.eq(
                "orbitProperties_pass", post_raw.get("orbitProperties_pass")
            )
        )
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
        .limit(6)
    )

    # Include the supplied reference explicitly so this composite is nonempty.
    history = (
        history_collection.map(smooth_backscatter)
        .merge(ee.ImageCollection.fromImages([pre]))
        .median()
        .setDefaultProjection(projection)
        .unmask(pre)
    )

    # Combining a recent observation and a temporal median reduces sensitivity
    # to an anomalously bright or dark reference acquisition.
    reference = pre.multiply(0.65).add(history.multiply(0.35))
    vv = post.select("VV")
    vh = post.select("VH")
    dvv = reference.select("VV").subtract(vv)
    dvh = reference.select("VH").subtract(vh)
    immediate_dvv = pre.select("VV").subtract(vv)

    # General-purpose radar thresholds, in dB, not event-location labels.
    open_inundation = (
        vv.lt(-15.0)
        .And(vh.lt(-21.0))
        .And(dvv.gt(2.2))
        .And(dvh.gt(1.3))
    )
    very_dark_inundation = (
        vv.lt(-18.0)
        .And(vh.lt(-24.0))
        .And(dvv.gt(1.5))
        .And(dvh.gt(1.0))
    )
    strong_change = (
        vv.lt(-13.0)
        .And(vh.lt(-20.0))
        .And(dvv.gt(4.5))
        .And(dvh.gt(3.0))
    )

    # Reject changes that exist only relative to the older temporal baseline.
    candidate = (
        open_inundation.Or(very_dark_inundation)
        .Or(strong_change)
        .And(immediate_dvv.gt(1.0))
    )

    pre_vv = pre.select("VV")
    pre_vh = pre.select("VH")
    historical_water = history.select("VV").lt(-16.5).And(
        history.select("VH").lt(-23.0)
    )
    recent_water = pre_vv.lt(-16.5).And(pre_vh.lt(-23.0))
    very_dark_recent_water = pre_vv.lt(-19.0).And(pre_vh.lt(-25.0))

    # Existing water is identified exclusively from pre-event SAR. A moderately
    # dark recent observation requires historical confirmation; exceptionally
    # dark recent water is excluded even without that confirmation.
    existing_water = recent_water.And(historical_water).Or(
        very_dark_recent_water
    )

    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    slope = ee.Terrain.slope(dem)

    candidate = (
        candidate.And(existing_water.Not())
        .And(slope.lt(6).unmask(1))
        .updateMask(county)
        .rename("candidate")
        .reproject(crs=task["crs"], crsTransform=task["window_transform"])
    )

    # Discard isolated radar speckle, retaining coherent patches >= 900 m².
    connected = candidate.selfMask().connectedPixelCount(
        maxSize=100, eightConnected=True
    )
    flood = (
        candidate.And(connected.gte(9).unmask(0))
        .unmask(0)
        .updateMask(county)
        .rename("flood")
        .toUint8()
    )

    receipt = runner_io_open.save_raster(flood, "flood")
    result = {
        "status": "OK",
        "method": {
            "family": "Dual-polarization SAR change detection with temporal water exclusion",
            "datasets": (
                "COPERNICUS/S1_GRD VV and VH; NASA/NASADEM_HGT/001 elevation "
                "for slope; supplied county mask."
            ),
            "scenes": (
                f"Post: {task['post_id']}; immediate pre-event: {task['pre_id']}; "
                "additional reference observations: up to six most recent IW "
                "dual-polarization scenes from 2017-05-15 through 2017-08-23, "
                "matching the post-event relative orbit and pass."
            ),
            "assumptions": (
                "New inundation generally lowers both VV and VH intensity. "
                "Intensity is spatially averaged before conversion back to dB. "
                "Pre-existing water is excluded using jointly dark VV/VH in "
                "the supplied pre-event scene and the historical median, or "
                "exceptionally dark VV/VH in the immediate pre-event scene. "
                "Only spatially coherent changes on slopes below six degrees "
                "are retained."
            ),
            "limitations": (
                "Dense vegetation and urban double-bounce flooding may be missed. "
                "Rainfall, agricultural changes, and radar geometry can mimic "
                "inundation. Pre-event water identification is SAR-derived and "
                "may confuse smooth land surfaces with water. Small patches "
                "below nine connected output pixels are removed."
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
