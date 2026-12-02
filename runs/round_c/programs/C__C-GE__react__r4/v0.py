from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def main() -> None:
    # 1. Initialize Earth Engine and retrieve county mask via runner helper first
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
    win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], crs, False)

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    pre_img = ee.Image(pre_id)
    post_img = ee.Image(post_id)

    # 2. Build multi-temporal pre-event baseline from same-orbit descending S1 scenes
    # Strictly before Harvey and no later than 2017-08-30T12:23:00Z
    s1_pre_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-05-01T00:00:00Z", "2017-08-24T00:00:00Z")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
        .select(["VV", "VH"])
    )

    base_med = s1_pre_col.median()
    base_std = s1_pre_col.reduce(ee.Reducer.stdDev())

    # 3. Speckle reduction at native ~20 m scale (2-pixel radius circular kernel)
    post_s = post_img.select(["VV", "VH"]).focal_mean(2, "circle", "pixels")
    pre_s = pre_img.select(["VV", "VH"]).focal_mean(2, "circle", "pixels")
    base_s = base_med.focal_mean(2, "circle", "pixels")
    std_s = base_std.focal_mean(2, "circle", "pixels")

    post_vv = post_s.select("VV")
    post_vh = post_s.select("VH")
    pre_vv = pre_s.select("VV")
    pre_vh = pre_s.select("VH")
    base_vv = base_s.select("VV")
    base_vh = base_s.select("VH")

    # Backscatter changes (post minus baseline and post minus immediate pre-event scene)
    dvv_base = post_vv.subtract(base_vv)
    dvh_base = post_vh.subtract(base_vh)
    dvv_pre = post_vv.subtract(pre_vv)
    dvh_pre = post_vh.subtract(pre_vh)

    # Multi-temporal z-scores of backscatter change
    z_vv = dvv_base.divide(std_s.select("VV_stdDev").max(0.75))
    z_vh = dvh_base.divide(std_s.select("VH_stdDev").max(0.75))

    # 4. Permitted hydro-topographic datasets
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")

    hnd = merit.select("hnd").unmask(0)
    merit_wat = merit.select("wat").unmask(0).gt(0)
    nasadem_swb = nasadem.select("swb").unmask(0).gt(0)
    slope = ee.Terrain.slope(nasadem.select("elevation")).unmask(0)

    # 5. Pre-existing permanent/seasonal water identification (excluded from flood)
    # Combine 10 m pre-event SAR water signatures with MERIT Hydro and NASADEM water masks.
    # Coarse hydro-mask edge pixels that were clearly dry land in pre-event SAR and
    # experienced a sharp >4 dB drop in post-event SAR are allowed as floodplain inundation.
    sar_perm_water = (
        base_vh.lt(-21.2).And(base_vv.lt(-15.0))
    ).Or(
        pre_vh.lt(-21.2).And(pre_vv.lt(-15.5)).And(base_vh.lt(-19.8))
    )

    coarse_water_mask = merit_wat.Or(nasadem_swb)
    clearly_dry_bank_later_flooded = (
        base_vh.gt(-18.5)
        .And(pre_vh.gt(-18.5))
        .And(base_vv.gt(-12.5))
        .And(pre_vv.gt(-12.5))
        .And(dvh_base.lt(-4.0))
        .And(dvh_pre.lt(-4.0))
        .And(post_vh.lt(-20.2))
    )
    hydro_perm_water = coarse_water_mask.And(clearly_dry_bank_later_flooded.Not())

    perm_water = sar_perm_water.Or(hydro_perm_water)
    land = county_mask.gt(0).And(perm_water.Not())

    # 6. Hysteresis (seed-and-grow) flood classification on non-water land
    topo_seed_ok = slope.lt(5.0).And(hnd.lt(12.0))
    topo_grow_ok = slope.lt(4.0).And(hnd.lt(8.0))

    # High-confidence flood seeds: strong drop in VH, VV, or joint VV+VH to low backscatter
    seed_vh = (
        post_vh.lt(-20.2)
        .And(dvh_base.lt(-3.0))
        .And(dvh_pre.lt(-2.5))
        .And(z_vh.lt(-2.2))
    )
    seed_vv = (
        post_vv.lt(-14.0)
        .And(post_vh.lt(-18.5))
        .And(dvv_base.lt(-3.0))
        .And(dvv_pre.lt(-2.5))
        .And(z_vv.lt(-2.2))
    )
    seed_dual = (
        post_vh.lt(-19.5)
        .And(post_vv.lt(-13.2))
        .And(dvh_base.add(dvv_base).lt(-5.5))
        .And(dvh_pre.add(dvv_pre).lt(-5.0))
        .And(z_vh.add(z_vv).lt(-4.0))
    )

    seeds = land.And(topo_seed_ok).And(seed_vh.Or(seed_vv).Or(seed_dual))

    # Growth envelope: moderate flood backscatter drop connected to high-confidence seeds
    grow_vh = (
        post_vh.lt(-19.2)
        .And(dvh_base.lt(-2.2))
        .And(dvh_pre.lt(-1.8))
        .And(z_vh.lt(-1.6))
    )
    grow_vv = (
        post_vv.lt(-13.2)
        .And(post_vh.lt(-18.2))
        .And(dvv_base.lt(-2.2))
        .And(dvv_pre.lt(-1.8))
        .And(z_vv.lt(-1.6))
    )
    grow_windy = (
        post_vh.lt(-18.8)
        .And(dvh_base.lt(-3.2))
        .And(dvh_pre.lt(-2.8))
        .And(z_vh.lt(-2.0))
        .And(hnd.lt(5.0))
    )
    grow_env = land.And(topo_grow_ok).And(grow_vh.Or(grow_vv).Or(grow_windy))

    # Region growing within ~60 m of seeds
    grown = seeds.focal_max(3, "circle", "pixels").And(grow_env).Or(seeds)
    grown = grown.focal_max(3, "circle", "pixels").And(grow_env).Or(grown)

    # 7. Morphological cleanup: fill 1-pixel holes and remove isolated noise specks
    local_density = grown.unmask(0).focal_mean(1.5, "circle", "pixels")
    cleaned = (
        grown.And(local_density.gte(0.30))
        .Or(land.And(grow_env).And(local_density.gte(0.65)))
    )

    # Ensure pre-existing water is strictly 0 and valid observation mask is preserved
    valid_obs = (
        post_img.select("VV").mask().gt(0)
        .And(post_img.select("VH").mask().gt(0))
        .And(pre_img.select("VV").mask().gt(0))
        .And(pre_img.select("VH").mask().gt(0))
        .And(county_mask.mask().gt(0))
    )

    flood_binary = (
        ee.Image(0)
        .where(cleaned.And(perm_water.Not()), 1)
        .updateMask(valid_obs)
        .rename("flood")
        .toUint8()
    )

    receipt = runner_io_open.save_raster(flood_binary, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Multi-temporal dual-polarization SAR change detection with hysteresis region growing and hydro-topographic conditioning",
            "datasets": "COPERNICUS/S1_GRD, MERIT/Hydro/v1_0_1, NASA/NASADEM_HGT/001, county_mask",
            "scenes": (
                f"Post-event: {post_id}; Immediate pre-event: {pre_id}; "
                "Pre-event baseline: 19 descending relative-orbit-143 IW GRDH scenes from 2017-05-01 to 2017-08-18"
            ),
            "assumptions": (
                "Open floodwater lowers C-band SAR backscatter (especially VH and VV) relative to both the immediate "
                "pre-event acquisition and the multi-month pre-event baseline median, within hydrologically plausible "
                "low-slope and low-Height-Above-Nearest-Drainage (HND) terrain. Pre-existing water is excluded (assigned 0) "
                "by combining persistent low-backscatter signatures in pre-event Sentinel-1 imagery with MERIT/Hydro (wat) "
                "and NASADEM (swb) water body masks, while allowing coarse water-mask boundary pixels that were clearly dry "
                "land in pre-event SAR and experienced a >4 dB post-event drop to be mapped as flooded shoreline."
            ),
            "limitations": (
                "C-band SAR can under-detect flooding beneath dense forest canopies or within steep urban street canyons "
                "where radar shadow, layover, or strong double-bounce scattering dominates over specular water attenuation; "
                "strong wind roughening on open water can also reduce VV contrast, which is mitigated here by emphasizing VH "
                "cross-polarization and multi-temporal z-scores."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }

    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
