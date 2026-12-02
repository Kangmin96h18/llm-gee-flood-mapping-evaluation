from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def main() -> None:
    inputs = runner_io_open.get_inputs()
    county_mask = inputs["county_mask"]

    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    pre_id = task["pre_id"]
    post_id = task["post_id"]

    post_raw = ee.Image(post_id).select(["VV", "VH"])
    pre_raw = ee.Image(pre_id).select(["VV", "VH"])

    # Single-pass spatial smoothing (radius 2 pixels = 20 m on the 10 m grid)
    stack = ee.Image.cat([
        post_raw.rename(["post_vv", "post_vh"]),
        pre_raw.rename(["pre_vv", "pre_vh"]),
    ]).focal_mean(2, "circle", "pixels")

    post_vv = stack.select("post_vv")
    post_vh = stack.select("post_vh")
    pre_vv = stack.select("pre_vv")
    pre_vh = stack.select("pre_vh")

    # Auxiliary terrain and hydrography datasets
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")
    slope = ee.Terrain.slope(nasadem.select("elevation"))
    hnd = merit.select("hnd").unmask(0)
    wat = merit.select("wat").unmask(0)
    swb = nasadem.select("swb").unmask(0)

    # Pre-existing water exclusion:
    # Combine NASADEM water bodies (swb > 0), MERIT Hydro permanent water (wat > 0,
    # except coarse 90 m channel-margin pixels that are clearly dry in 10 m pre-event SAR),
    # and pixels that already exhibited open-water low backscatter in the pre-event scene.
    merit_dry_margin = pre_vh.gt(-18.5).And(pre_vv.gt(-12.0)).And(swb.eq(0))
    perm_merit = wat.gt(0).And(merit_dry_margin.Not())
    perm_swb = swb.gt(0)
    perm_sar = pre_vh.lt(-21.5).And(pre_vv.lt(-15.5))
    perm_water = perm_merit.Or(perm_swb).Or(perm_sar)

    # Topographic plausibility constraint for floodwater accumulation
    topo_ok = slope.lt(8.0).And(hnd.lt(12.0))
    valid_land = perm_water.Not().And(topo_ok)

    # Dual-polarization backscatter change (post minus pre in dB)
    dvh = post_vh.subtract(pre_vh)
    dvv = post_vv.subtract(pre_vv)

    # Flood detection combining VH specular drop, dual-pol VV+VH drop, and low-HAND floodplain response
    cond_vh = post_vh.lt(-20.5).And(dvh.lt(-2.8))
    cond_dual = (
        post_vh.lt(-19.8)
        .And(post_vv.lt(-14.0))
        .And(dvh.lt(-2.0))
        .And(dvv.lt(-2.5))
    )
    cond_lowland = post_vh.lt(-21.2).And(dvh.lt(-2.2)).And(hnd.lt(5.0))

    is_flood = cond_vh.Or(cond_dual).Or(cond_lowland).And(valid_land)

    valid_obs = (
        post_raw.select("VH").mask().gt(0)
        .And(post_raw.select("VV").mask().gt(0))
        .And(pre_raw.select("VH").mask().gt(0))
        .And(pre_raw.select("VV").mask().gt(0))
        .And(county_mask.mask().gt(0))
    )

    flood_img = (
        ee.Image(0)
        .where(is_flood, 1)
        .rename("flood")
        .toUint8()
        .updateMask(valid_obs)
    )

    receipt = runner_io_open.save_raster(flood_img, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Dual-polarization bi-temporal SAR change detection with hydro-topographic constraints",
            "datasets": "COPERNICUS/S1_GRD, NASA/NASADEM_HGT/001, MERIT/Hydro/v1_0_1, county_mask",
            "scenes": f"Post-event: {post_id}; Pre-event: {pre_id}",
            "assumptions": (
                "Surface flooding produces low post-event SAR backscatter and a significant negative "
                "backscatter change (post minus pre) in VH and/or VV polarizations on plausible terrain "
                "(slope < 8 deg, HAND < 12 m). Pre-existing permanent water (rivers, lakes, reservoirs) "
                "is excluded and mapped as non-flood (0) using the union of NASADEM swb, MERIT Hydro wat "
                "(refined along coarse 90 m channel margins where 10 m pre-event SAR confirms dry land), "
                "and pixels with low water-like backscatter in the pre-event S1 acquisition."
            ),
            "limitations": (
                "Flooding beneath dense forest canopies or in dense urban canyons lacking open-water "
                "specular reflection may be omitted; strong wind roughening on open water can raise VV "
                "backscatter, which is mitigated by incorporating cross-polarized VH criteria."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }
    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
