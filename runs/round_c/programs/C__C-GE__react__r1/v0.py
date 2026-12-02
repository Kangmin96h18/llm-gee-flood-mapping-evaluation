from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def main() -> None:
    # 1. Initialize Earth Engine and retrieve the county mask first as required
    inputs = runner_io_open.get_inputs()
    county_mask = inputs["county_mask"]

    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    crs = task["crs"]
    transform = task["window_transform"]
    width = task["width"]
    height = task["height"]

    xmin = transform[2]
    xmax = xmin + width * transform[0]
    ymax = transform[5]
    ymin = ymax + height * transform[4]
    win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    # 2. Load post-event, pre-event, and same-orbit pre-event baseline Sentinel-1 IW scenes
    post_raw = ee.Image(post_id).select(["VV", "VH"])
    pre_raw = ee.Image(pre_id).select(["VV", "VH"])

    s1_base_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-03-01", "2017-08-24T00:00:00Z")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
        .select(["VV", "VH"])
    )

    base_med_raw = s1_base_col.median()

    # Local speckle suppression using a 20 m radius circular focal mean
    def smooth(img: ee.Image) -> ee.Image:
        return img.focal_mean(20, "circle", "meters")

    post_s = smooth(post_raw)
    pre_s = smooth(pre_raw)
    base_s = smooth(base_med_raw)

    # 3. Load permitted topographic and hydrographic datasets
    nasadem = ee.Image("NASA/NASADEM_HGT/001")
    elevation = nasadem.select("elevation")
    swb = nasadem.select("swb")
    slope = ee.Terrain.slope(elevation)

    merit = ee.Image("MERIT/Hydro/v1_0_1")
    wat = merit.select("wat")
    hnd = merit.select("hnd")

    # 4. Identify pre-existing / permanent water to exclude from flood extent
    # SAR-derived persistent water or dark specular surfaces prior to the event
    pw_sar_base = (
        base_s.select("VH").lt(-21.2)
        .Or(base_s.select("VV").lt(-14.8))
        .Or(base_s.select("VH").lt(-20.2).And(base_s.select("VV").lt(-14.0)))
    )
    pw_sar_pre = pre_s.select("VH").lt(-21.6).And(pre_s.select("VV").lt(-14.6))

    # Coarse hydrographic water masks (MERIT 90m wat and NASADEM 30m swb),
    # refined at 10m so clearly dry vegetated/built riverbanks in 90m MERIT pixels remain testable
    clearly_dry_bank = (
        swb.eq(0)
        .And(base_s.select("VH").gt(-18.2))
        .And(pre_s.select("VH").gt(-18.2))
        .And(base_s.select("VV").gt(-11.8))
        .And(pre_s.select("VV").gt(-11.8))
    )
    pw_hydro = swb.gt(0).Or(wat.gt(0).And(clearly_dry_bank.Not()))

    permanent_water = pw_sar_base.Or(pw_sar_pre).Or(pw_hydro)
    candidate_land = county_mask.gt(0).And(permanent_water.Not())

    # 5. Multi-polarisation change detection (post vs multi-temporal baseline & immediate pre-scene)
    dVV_med = post_s.select("VV").subtract(base_s.select("VV"))
    dVH_med = post_s.select("VH").subtract(base_s.select("VH"))
    dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
    dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))

    # Criterion A: Strong post-event specular water signature with clear backscatter decrease
    c_vh_dark = post_s.select("VH").lt(-21.0).And(dVH_med.lt(-2.5)).And(dVH_pre.lt(-2.0))
    c_vv_dark = post_s.select("VV").lt(-14.0).And(dVV_med.lt(-2.5)).And(dVV_pre.lt(-2.0))
    c_dual_dark = (
        post_s.select("VH").lt(-20.2)
        .And(post_s.select("VV").lt(-13.2))
        .And(dVH_med.lt(-2.2))
        .And(dVV_med.lt(-2.0))
    )

    # Criterion B: Large backscatter drop in both baseline and pre-event comparisons
    c_vh_drop = dVH_med.lt(-3.5).And(dVH_pre.lt(-3.0)).And(post_s.select("VH").lt(-18.8))
    c_vv_drop = dVV_med.lt(-3.5).And(dVV_pre.lt(-3.0)).And(post_s.select("VV").lt(-12.5))

    # Topographic plausibility constraints using HAND and slope
    terrain_plausible = hnd.lt(12.0).And(slope.lt(5.0))

    raw_flood = (
        c_vh_dark.Or(c_vv_dark)
        .Or(c_dual_dark)
        .Or(c_vh_drop)
        .Or(c_vv_drop)
        .And(candidate_land)
        .And(terrain_plausible)
    )

    # Morphological spatial regularization (15 m circular mode filter) to remove isolated speckle
    smoothed_flood = (
        raw_flood.focal_mode(15, "circle", "meters")
        .gt(0.5)
        .And(candidate_land)
        .And(terrain_plausible)
    )

    # Valid observation mask within the county
    valid_obs = (
        county_mask.gt(0)
        .And(post_raw.select("VV").mask())
        .And(post_raw.select("VH").mask())
    )

    # Single-band binary classification (0 = not flood, 1 = flood), unmasked on valid county pixels
    flood_map = (
        ee.Image(0)
        .where(smoothed_flood, 1)
        .updateMask(valid_obs)
        .rename("flood")
        .toUint8()
    )

    receipt = runner_io_open.save_raster(flood_map, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "multi-temporal dual-polarisation SAR change detection with hydro-topographic constraints",
            "datasets": "COPERNICUS/S1_GRD, NASA/NASADEM_HGT/001, MERIT/Hydro/v1_0_1, county_mask",
            "scenes": (
                f"Post-event: {post_id}; Immediate pre-event: {pre_id}; "
                "Pre-event baseline: COPERNICUS/S1_GRD IW orbit 143 scenes from 2017-03-01 to 2017-08-23"
            ),
            "assumptions": (
                "Pre-existing water is excluded by combining persistent low-backscatter masks from the "
                "multi-temporal pre-event Sentinel-1 baseline and immediate pre-event scene with water "
                "masks from NASADEM (swb) and MERIT Hydro (wat), while preserving 10 m riverbank pixels "
                "within coarse 90 m MERIT water cells that exhibit consistently high pre-event radar "
                "backscatter. Flooded land is assumed to exhibit a substantial decrease in VV and/or VH "
                "backscatter relative to both the pre-event median baseline and immediate pre-event scene "
                "within topographically plausible low-slope and low-HAND areas."
            ),
            "limitations": (
                "C-band SAR cannot reliably detect flooding beneath dense closed forest canopies or in "
                "narrow urban street canyons obscured by radar layover and shadow; wind roughening on "
                "open water or double-bounce scattering in partially inundated dense structures can also "
                "attenuate specular backscatter decreases."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }

    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
