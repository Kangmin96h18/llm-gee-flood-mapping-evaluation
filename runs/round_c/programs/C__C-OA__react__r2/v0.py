"""Sentinel-1 change mapping of newly inundated land."""
import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    tr = task['window_transform']
    xmin = tr[2]
    ymax = tr[5]
    xmax = xmin + task['width'] * tr[0]
    ymin = ymax + task['height'] * tr[4]
    region = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], task['crs'], False)
    post_raw = ee.Image(task['post_id'])
    projection = post_raw.select('VV').projection()
    pre_collection = (ee.ImageCollection('COPERNICUS/S1_GRD')
                      .filterBounds(region)
                      .filterDate('2017-07-01', '2017-08-25')
                      .filter(ee.Filter.eq('instrumentMode', 'IW'))
                      .filter(ee.Filter.eq('relativeOrbitNumber_start', post_raw.get('relativeOrbitNumber_start')))
                      .filter(ee.Filter.eq('orbitProperties_pass', post_raw.get('orbitProperties_pass')))
                      .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
                      .select(['VV', 'VH']))

    def smooth(image):
        # Average power, not decibels, in a modest speckle-reduction window.
        return (ee.Image.constant(10).pow(image.divide(10))
                .focal_mean(radius=25, kernelType='circle', units='meters')
                .log10().multiply(10))

    baseline_raw = pre_collection.median().setDefaultProjection(projection)
    recent_raw = pre_collection.filterDate('2017-08-01', '2017-08-25').median().setDefaultProjection(projection)
    baseline = smooth(baseline_raw)
    recent = smooth(recent_raw)
    post = smooth(post_raw.select(['VV', 'VH']))
    vv = post.select('VV')
    vh = post.select('VH')
    bvv = baseline.select('VV')
    bvh = baseline.select('VH')
    dv = vv.subtract(bvv)
    dh = vh.subtract(bvh)
    pol_change = dv.subtract(dh)
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').resample('bilinear')

    # A pre-event water mask accounts for rough water, which can be bright in VV
    # but is usually still dark in cross-polarization. Include recent water too.
    existing_water = (bvh.lt(-22).Or(bvv.lt(-16.5))
                      .Or(recent.select('VH').lt(-22))
                      .Or(recent.select('VV').lt(-16.5)))
    new_land = existing_water.Not()

    # Open inundation, including roughened water and partially inundated pixels.
    dark_water = (vh.lt(-20).And(dh.lt(-2.0))
                  .Or(vv.lt(-15).And(dv.lt(-2.0)))
                  .Or(vh.lt(-18.5).And(dh.lt(-3.0)).And(vv.lt(-10.5))))
    dark_water = dark_water.And(hand.lt(12).Or(dh.lt(-6))).And(new_land)
    seed = dark_water.And(dark_water.connectedPixelCount(100, True).gte(8))

    # Mixed shoreline pixels may be appreciably brighter than open floodwater.
    near_seed = seed.focal_max(radius=60, kernelType='circle', units='meters')
    mixed_water = (near_seed.And(hand.lt(8)).And(new_land)
                   .And(dh.lt(-1.8).And(vh.lt(-17.5))
                        .Or(dv.lt(-2.0).And(vv.lt(-12.5)))))

    # A separate, conservative double-bounce branch for flooded vegetation.
    # Require a co-polarized increase relative to both the baseline and VH;
    # ordinary wet canopy brightening in both polarizations is not enough.
    near_water = seed.Or(existing_water).focal_max(radius=450, kernelType='circle', units='meters')
    vegetation = bvh.gt(-19).And(bvv.lt(-5)).And(bvv.gt(-14))
    bounce = (dv.gt(2.5).And(pol_change.gt(2.0))
              .And(vv.subtract(vh).gt(8.0))
              .And(vegetation).And(new_land)
              .And(hand.lt(3.5))
              .And(near_water.Or(hand.lt(1.5).And(dv.gt(3.5)))))
    bounce = bounce.And(bounce.connectedPixelCount(100, True).gte(12))

    flood = seed.Or(mixed_water).Or(bounce)
    # Close sub-resolution gaps, but do not extend into pre-existing water.
    closed = (flood.focal_max(radius=15, kernelType='circle', units='meters')
              .focal_min(radius=15, kernelType='circle', units='meters'))
    flood = closed.And(new_land)
    flood = flood.And(flood.connectedPixelCount(100, True).gte(10))
    valid = post_raw.select(['VV', 'VH']).mask().reduce(ee.Reducer.min())
    valid = valid.And(baseline_raw.mask().reduce(ee.Reducer.min()))
    output = flood.unmask(0).rename('flood').toUint8().updateMask(valid).updateMask(county)
    receipt = runner_io_open.save_raster(output, 'flood')
    scene_ids = pre_collection.aggregate_array('system:index').getInfo()
    result = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization multitemporal SAR change detection with lowland-constrained vegetation double bounce',
            'datasets': 'COPERNICUS/S1_GRD; MERIT/Hydro/v1_0_1 hnd; supplied county mask',
            'scenes': 'Post: ' + task['post_id'] + '; pre-event same-orbit July 1-August 24 scenes: ' + ', '.join(scene_ids),
            'assumptions': 'Pre-existing water is excluded using low VV or VH backscatter in the pre-event summer median or August median. New darkening indicates open inundation; polarization-selective VV brightening on low-HAND vegetated land can indicate flooded vegetation. Spatial filtering rejects small isolated changes.',
            'limitations': 'C-band cannot reliably observe water beneath dense canopy or among buildings. Wind, soil moisture, seasonal vegetation changes and radar geometry can mimic inundation. HAND is coarse and not a measured flood level. The pre-event SAR water mask can miss rough permanent water or exclude transient pre-event wet areas.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
