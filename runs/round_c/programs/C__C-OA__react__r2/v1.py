"""Map new inundation with pre/post Sentinel-1 polarization changes."""
import json
from pathlib import Path
import urllib.error
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    t = task['window_transform']
    region = ee.Geometry.Rectangle([t[2], t[5] + task['height'] * t[4],
                                    t[2] + task['width'] * t[0], t[5]], task['crs'], False)
    # SAR's effective spatial resolution is coarser than the delivered 10 m grid.
    # Carry out neighborhood operations on a registered 20 m analysis grid.
    proj = ee.Projection(task['crs'], [20, 0, t[2], 0, -20, t[5]])
    post_raw = ee.Image(task['post_id']).select(['VV', 'VH'])
    col = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region)
           .filterDate('2017-07-25', '2017-08-25')
           .filter(ee.Filter.eq('instrumentMode', 'IW'))
           .filter(ee.Filter.eq('relativeOrbitNumber_start', ee.Image(task['post_id']).get('relativeOrbitNumber_start')))
           .filter(ee.Filter.eq('orbitProperties_pass', ee.Image(task['post_id']).get('orbitProperties_pass')))
           .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
           .select(['VV', 'VH']))
    def smooth(image):
        image = image.reproject(proj)
        return (image.multiply(0.1).exp().log().multiply(10)
                if False else ee.Image.constant(10).reproject(proj).pow(image.divide(10))
                .focal_mean(25, 'circle', 'meters').log10().multiply(10))
    baseline_raw = col.median().setDefaultProjection(proj)
    recent_raw = col.filterDate('2017-08-01', '2017-08-25').median().setDefaultProjection(proj)
    b = smooth(baseline_raw)
    r = smooth(recent_raw)
    p = smooth(post_raw)
    vv, vh = p.select('VV'), p.select('VH')
    bv, bh = b.select('VV'), b.select('VH')
    dv, dh = vv.subtract(bv), vh.subtract(bh)
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').resample('bilinear').reproject(proj)
    existing = (bh.lt(-22).Or(bv.lt(-16.5))
                .Or(r.select('VH').lt(-22)).Or(r.select('VV').lt(-16.5)))
    land = existing.Not()
    dark = (vh.lt(-20).And(dh.lt(-2))
            .Or(vv.lt(-15).And(dv.lt(-2)))
            .Or(vh.lt(-18.5).And(dh.lt(-3)).And(vv.lt(-10.5))))
    dark = dark.And(hand.lt(12).Or(dh.lt(-6))).And(land)
    seed = dark.And(dark.connectedPixelCount(64, True).gte(3))
    near = seed.focal_max(60, 'circle', 'meters')
    mixed = (near.And(hand.lt(8)).And(land)
             .And(dh.lt(-1.8).And(vh.lt(-17.5))
                  .Or(dv.lt(-2).And(vv.lt(-12.5)))))
    distance = seed.Or(existing).unmask(0).fastDistanceTransform(32).sqrt().multiply(20)
    bounce = (dv.gt(2.5).And(dv.subtract(dh).gt(2))
              .And(vv.subtract(vh).gt(8))
              .And(bh.gt(-19)).And(bv.lt(-5)).And(bv.gt(-14))
              .And(land).And(hand.lt(3.5))
              .And(distance.lt(450).Or(hand.lt(1.5).And(dv.gt(3.5)))))
    bounce = bounce.And(bounce.connectedPixelCount(64, True).gte(4))
    flood = seed.Or(mixed).Or(bounce)
    flood = flood.focal_max(20, 'circle', 'meters').focal_min(20, 'circle', 'meters').And(land)
    flood = flood.And(flood.connectedPixelCount(64, True).gte(4))
    valid = post_raw.mask().reduce(ee.Reducer.min()).And(baseline_raw.mask().reduce(ee.Reducer.min()))
    output = flood.unmask(0).rename('flood').toUint8().updateMask(valid).updateMask(county)
    scene_ids = col.aggregate_array('system:index').getInfo()
    try:
        receipt = runner_io_open.save_raster(output, 'flood')
    except urllib.error.HTTPError as error:
        print(error.read().decode('utf-8', errors='replace'))
        raise
    result = {'status': 'OK', 'method': {
        'family': 'Multitemporal dual-polarization SAR change detection with lowland-constrained double bounce',
        'datasets': 'COPERNICUS/S1_GRD; MERIT/Hydro/v1_0_1 hnd; supplied county mask',
        'scenes': 'Post: ' + task['post_id'] + '; pre-event scenes: ' + ', '.join(scene_ids),
        'assumptions': 'Pre-existing water is excluded using low VV or VH in either the July 25-August 24 median or the August pre-event median. New low backscatter with temporal darkening indicates open inundation. Selective VV brightening on low-HAND vegetated land is interpreted as possible flooded vegetation. Spatial analysis uses a 20 m grid and is returned on the required 10 m grid.',
        'limitations': 'Dense canopy and buildings obscure inundation. Wind, vegetation and soil moisture can mimic radar changes. HAND is coarse and not a measured flood level. Permanent rough water may escape the pre-event water mask; transient pre-event wet surfaces can be excluded. Small flooded patches are removed by spatial filtering.'
    }, 'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
