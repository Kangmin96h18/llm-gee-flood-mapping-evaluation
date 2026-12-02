from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def to_lin(img, ee):
    return ee.Image(10.0).pow(img.divide(10.0))


def to_db(img):
    return img.log10().multiply(10.0)


def main() -> None:
    inputs = runner_io_open.get_inputs()
    county_mask = inputs["county_mask"]

    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    crs = task["crs"]
    transform = task["window_transform"]
    width = task["width"]
    height = task["height"]

    xmin = transform[2]
    ymax = transform[5]
    xmax = xmin + width * transform[0]
    ymin = ymax + height * transform[4]
    win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    post_raw = ee.Image(post_id).select(["VV", "VH"])
    pre_raw = ee.Image(pre_id).select(["VV", "VH"])

    orbit = ee.Image(post_id).get("relativeOrbitNumber_start")
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-03-01", "2017-08-24")
        .filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select(["VV", "VH"])
    )

    # Spatial speckle reduction in linear power domain for pre/post pair and multi-temporal median
    post_s = to_db(to_lin(post_raw, ee).focal_mean(20, "circle", "meters"))
    pre_s = to_db(to_lin(pre_raw, ee).focal_mean(20, "circle", "meters"))
    med_s = s1_col.median().focal_mean(20, "circle", "meters")

    post_vv = post_s.select("VV")
    post_vh = post_s.select("VH")
    pre_vv = pre_s.select("VV")
    pre_vh = pre_s.select("VH")
    med_vv = med_s.select("VV")
    med_vh = med_s.select("VH")

    # Auxiliary terrain and hydrography datasets
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")
    slope = ee.Terrain.slope(nasadem.select("elevation"))
    hnd = merit.select("hnd").unmask(0)
    wat = merit.select("wat").unmask(0)
    swb = nasadem.select("swb").unmask(0)

    # Pre-existing water mask combining hydrography datasets and pre-event SAR water signature.
    # Coarse 90m MERIT water pixels along narrow bayous that are clearly dry land in 10m pre-event SAR
    # and not flagged in 30m NASADEM swb are retained as candidate land.
    merit_clearly_dry_pre = (
        med_vh.gt(-18.5)
        .And(pre_vh.gt(-18.5))
        .And(med_vv.gt(-12.0))
        .And(pre_vv.gt(-12.0))
        .And(swb.eq(0))
    )
    perm_merit = wat.gt(0).And(merit_clearly_dry_pre.Not())
    perm_swb = swb.gt(0)
    perm_sar = (
        med_vh.lt(-21.8)
        .And(pre_vh.lt(-21.2))
        .And(med_vv.lt(-15.5).Or(pre_vv.lt(-15.0)))
    )
    perm_water = perm_merit.Or(perm_swb).Or(perm_sar)

    # Topographic constraint for plausible surface inundation
    topo_ok = slope.lt(8.0).And(hnd.lt(12.0))
    valid_land = perm_water.Not().And(topo_ok)

    # Blended pre-event baseline (60% multi-temporal median, 40% immediate pre-event scene)
    base_vh = med_vh.multiply(0.6).add(pre_vh.multiply(0.4))
    base_vv = med_vv.multiply(0.6).add(pre_vv.multiply(0.4))

    dvh = post_vh.subtract(base_vh)
    dvv = post_vv.subtract(base_vv)
    dvh_pair = post_vh.subtract(pre_vh)
    dvv_pair = post_vv.subtract(pre_vv)

    # Hysteresis flood classification: high-confidence core seeds + contextual support
    core_vh = post_vh.lt(-20.8).And(dvh.lt(-2.8)).And(dvh_pair.lt(-2.2))
    core_dual = (
        post_vh.lt(-20.0)
        .And(post_vv.lt(-14.0))
        .And(dvh.lt(-2.2))
        .And(dvv.lt(-2.5))
        .And(dvh_pair.lt(-1.8))
    )
    core = core_vh.Or(core_dual).And(valid_land)

    support_vh = post_vh.lt(-20.0).And(dvh.lt(-2.2)).And(dvh_pair.lt(-1.6))
    support_dual = (
        post_vh.lt(-19.5)
        .And(post_vv.lt(-13.5))
        .And(dvh.lt(-1.6))
        .And(dvv.lt(-2.0))
        .And(dvv_pair.lt(-1.6))
    )
    support = support_vh.Or(support_dual).And(valid_land)

    grown = core.focal_max(30, "circle", "meters").And(support).Or(core)

    # Morphological majority smoothing to remove isolated speckle and fill pinholes
    cleaned = grown.focal_mean(15, "circle", "meters").gte(0.5).And(valid_land)

    # Valid SAR coverage mask within the county
    valid_obs = (
        post_raw.select("VH").mask().gt(0)
        .And(post_raw.select("VV").mask().gt(0))
        .And(pre_raw.select("VH").mask().gt(0))
        .And(county_mask.mask().gt(0))
    )

    flood_img = (
        ee.Image(0)
        .where(cleaned, 1)
        .rename("flood")
        .toUint8()
        .updateMask(valid_obs)
    )

    receipt = runner_io_open.save_raster(flood_img, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Multi-temporal dual-polarization SAR change detection with hysteresis region growing and hydro-topographic constraints",
            "datasets": "COPERNICUS/S1_GRD, NASA/NASADEM_HGT/001, MERIT/Hydro/v1_0_1, county_mask",
            "scenes": f"Post-event: {post_id}; Immediate pre-event: {pre_id}; Multi-temporal baseline: COPERNICUS/S1_GRD IW scenes in relative orbit 143 from 2017-03-01 to 2017-08-24",
            "assumptions": (
                "Open floodwater causes a specular decrease in VH and VV backscatter relative to both the "
                "immediate pre-event acquisition and the multi-temporal pre-event median. Pre-existing permanent "
                "water (rivers, lakes, reservoirs) is excluded and classified as non-flood (0) using the union of "
                "NASADEM swb, MERIT Hydro wat (refined where 10 m pre-event SAR confirms dry land on coarse 90 m "
                "channel margins), and pixels exhibiting persistently low water-like SAR backscatter across the "
                "pre-event baseline and pre-event scene."
            ),
            "limitations": (
                "Dense urban double-bounce or closed tree canopies over standing water without specular backscatter "
                "reduction may be under-detected; strong wind roughening on open water can elevate VV backscatter, "
                "which is mitigated by weighting cross-polarized VH backscatter."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }
    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
