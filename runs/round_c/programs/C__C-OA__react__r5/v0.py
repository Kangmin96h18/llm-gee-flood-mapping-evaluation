"""Map new inundation from pre-event and event Sentinel-1 dual polarization."""
import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']

    a, b, c, d, e, f = task['window_transform']
    width, height = task['width'], task['height']
    region = ee.Geometry.Rectangle(
        [c, f + e * height, c + a * width, f], task['crs'], False)
    post_raw = ee.Image(task['post_id'])
    pre_raw = ee.Image(task['pre_id'])
    projection = post_raw.select('VV').projection()
    history = (ee.ImageCollection('COPERNICUS/S1_GRD')
               .filterBounds(region)
               .filterDate('2017-07-01', '2017-08-25')
               .filter(ee.Filter.eq('instrumentMode', 'IW'))
               .filter(ee.Filter.eq('relativeOrbitNumber_start',
                                    post_raw.get('relativeOrbitNumber_start')))
               .filter(ee.Filter.eq('orbitProperties_pass',
                                    post_raw.get('orbitProperties_pass')))
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
               .select(['VV', 'VH']))

    # Median filtering in logarithmic units suppresses isolated speckle while
    # preserving water/land boundaries. The temporal median is assigned the
    # scene's native projection before any spatial-neighborhood operation.
    baseline = (history.median().setDefaultProjection(projection)
                .focal_median(20, 'circle', 'meters'))
    post = post_raw.select(['VV', 'VH']).focal_median(20, 'circle', 'meters')
    pre = pre_raw.select(['VV', 'VH']).focal_median(20, 'circle', 'meters')
    vv, vh = post.select('VV'), post.select('VH')
    bv, bh = baseline.select('VV'), baseline.select('VH')
    dv, dh = vv.subtract(bv), vh.subtract(bh)

    # Exclude persistent water, including dark pre-event water even when its
    # event VV return becomes brighter owing to wind roughening.
    permanent = (bv.lt(-16).And(bh.lt(-21))
                 .Or(bh.lt(-23))
                 .Or(pre.select('VV').lt(-17)
                     .And(pre.select('VH').lt(-22))
                     .And(bv.lt(-14.5))))

    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').unmask(0)
    dem = ee.Image('NASA/NASADEM_HGT/001').select('elevation')
    slope = ee.Terrain.slope(dem)
    terrain_ok = hand.lte(15).And(slope.lt(5))

    # VH retains sensitivity to smooth water when wind raises VV. A separate
    # VV route retains very dark water, and large dual-channel changes identify
    # somewhat rougher/partially mixed inundation.
    seeds = (vh.lt(-20.5).And(dh.lt(-2))
             .Or(vv.lt(-16).And(dv.lt(-2.5)).And(vh.lt(-19)))
             .Or(vh.lt(-19).And(dh.lt(-4))
                 .And(vv.lt(-12)).And(dv.lt(-1.5)))
    lowland_change = (hand.lt(4).And(vh.lt(-19)).And(dh.lt(-2.5))
                      .And(vv.lt(-12.5)).And(dv.lt(-1.5)))
    seeds = (seeds.Or(lowland_change).And(permanent.Not())
             .And(terrain_ok).unmask(0))

    # Recover mixed shoreline pixels only close to stronger SAR evidence;
    # do not indiscriminately fill low terrain or entire drainage basins.
    near_seed = seeds.focal_max(60, 'circle', 'meters')
    fringe = (vh.lt(-18.5).And(dh.lt(-1.5))
              .And(vv.lt(-11.5)).And(dv.lt(-0.7)))
    windy_fringe = vh.lt(-21).And(dh.lt(-1)).And(vv.lt(-11))
    candidate = (seeds.Or(near_seed.And(fringe.Or(windy_fringe)))
                 .And(permanent.Not()).And(terrain_ok).unmask(0))
    # Count connected positives only; retain zeros as explicit classifications.
    patch_size = candidate.selfMask().connectedPixelCount(128, True)
    flood = candidate.And(patch_size.unmask(0).gte(8)).rename('flood').toUint8()
    valid = (post_raw.select('VV').mask()
             .And(post_raw.select('VH').mask())
             .And(baseline.select('VV').mask())
             .And(baseline.select('VH').mask()))
    flood = flood.updateMask(valid).updateMask(county)
    receipt = runner_io_open.save_raster(flood, 'flood')
    result = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization multitemporal SAR change detection with local region growth and terrain screening',
            'datasets': 'COPERNICUS/S1_GRD; MERIT/Hydro/v1_0_1 hnd; NASA/NASADEM_HGT/001 elevation; supplied county mask',
            'scenes': ('Post-event: ' + task['post_id'] + '; explicit pre-event: ' + task['pre_id'] +
                       '; baseline: all dual-polarization IW scenes covering the window from 2017-07-01 through 2017-08-24, matching the post-event relative orbit and pass.'),
            'assumptions': 'New low VV/VH backscatter accompanied by a decrease relative to the pre-event temporal median indicates inundation. Pre-existing water is excluded using persistently low temporal-median VV/VH or dark water in the supplied pre-event scene. Lower-confidence edge pixels require proximity to stronger change evidence; steep or high-HAND terrain is excluded.',
            'limitations': 'Dense canopy and urban double-bounce flooding may be missed. Rough water, narrow channels, mixed shoreline pixels, radar shadow, and temporal changes in agricultural surfaces can be ambiguous. HAND is coarse and is used only as a broad plausibility screen. No observation after the target acquisition is used.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
