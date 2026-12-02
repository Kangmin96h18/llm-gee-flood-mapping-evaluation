"""Sentinel-1 flood mapping, using only pre-event radar and hydrological terrain."""
import json
import sys
from pathlib import Path
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    t = task['window_transform']
    region = ee.Geometry.Rectangle([t[2], t[5] + task['height'] * t[4],
                                    t[2] + task['width'] * t[0], t[5]], task['crs'], False)
    grid = ee.Projection(task['crs'], [30, 0, t[2], 0, -30, t[5]])
    post_source = ee.Image(task['post_id'])
    collection = (ee.ImageCollection('COPERNICUS/S1_GRD')
                  .filterBounds(region).filterDate('2017-08-01', '2017-08-25')
                  .filter(ee.Filter.eq('relativeOrbitNumber_start', post_source.get('relativeOrbitNumber_start')))
                  .filter(ee.Filter.eq('orbitProperties_pass', post_source.get('orbitProperties_pass')))
                  .filter(ee.Filter.eq('instrumentMode', 'IW'))
                  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
                  .select(['VV', 'VH']))

    def smooth(image):
        # Explicitly preserve band names and the analysis projection.
        image = image.select(['VV', 'VH']).reproject(grid)
        power = image.multiply(0.23025850929940458).exp()
        return power.focal_mean(30, 'circle', 'meters').log().multiply(4.342944819032518)

    pre = smooth(collection.median().setDefaultProjection(grid))
    post = smooth(post_source)
    immediate_pre = smooth(ee.Image(task['pre_id']))
    vv = post.select('VV')
    vh = post.select('VH')
    bv = pre.select('VV')
    bh = pre.select('VH')
    dv = vv.subtract(bv)
    dh = vh.subtract(bh)
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').reproject(grid)
    water = (bh.lt(-22).Or(bv.lt(-16.5))
             .Or(immediate_pre.select('VH').lt(-23))
             .Or(immediate_pre.select('VV').lt(-18)))
    dark = (vh.lt(-20).And(dh.lt(-2))
            .Or(vv.lt(-15).And(dv.lt(-2)))
            .Or(vh.lt(-18.5).And(dh.lt(-3)).And(vv.lt(-10.5))))
    dark = dark.And(hand.lt(12).Or(dh.lt(-6)))
    bounce = (dv.gt(3).And(dv.subtract(dh).gt(2.5))
              .And(vv.subtract(vh).gt(8))
              .And(bh.gt(-19)).And(bv.lt(-5)).And(bv.gt(-14))
              .And(hand.lt(2.5)))
    flood = dark.Or(bounce).And(water.Not())
    flood = flood.And(flood.connectedPixelCount(32, True).gte(3))
    valid = post_source.select('VV').mask().And(pre.select('VV').mask())
    output = flood.unmask(0).toUint8().rename('flood').updateMask(valid).updateMask(inputs['county_mask'])
    method = {
        'family': 'Dual-polarization SAR temporal change detection, with a terrain-constrained flooded-vegetation branch',
        'datasets': 'COPERNICUS/S1_GRD; MERIT/Hydro/v1_0_1 hnd; supplied county mask',
        'scenes': 'Post: ' + task['post_id'] + '; supplied pre: ' + task['pre_id'] + '; same-orbit baseline: ' + ', '.join(collection.aggregate_array('system:index').getInfo()),
        'assumptions': 'Pre-existing water is excluded using low pre-event VV or VH in the August median or the supplied pre-event scene. New darkening with low post-event backscatter indicates open inundation. Strong polarization-selective VV brightening in low-HAND vegetated areas indicates possible flooded vegetation. Neighborhood analysis is performed at 30 m and delivered on the prescribed 10 m grid.',
        'limitations': 'Canopy and buildings obscure water. Wind, vegetation changes and wet soils can mimic inundation. The coarse HAND layer does not provide actual flood stages. Radar-derived pre-existing water can miss rough water and exclude transient pre-event water. Small patches and narrow flooded features can be lost.'
    }
    try:
        receipt = runner_io_open.save_raster(output, 'flood')
    except Exception as error:
        if hasattr(error, 'read'):
            print(error.read().decode('utf-8', errors='replace'), file=sys.stderr)
        print(str(error), file=sys.stderr)
        method['limitations'] += ' Raster computation or delivery failed; no map is claimed.'
        result = {'status': 'CANNOT_COMPLETE', 'method': method, 'outputs': {}}
    else:
        result = {'status': 'OK', 'method': method, 'outputs': {'flood': receipt}}
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
