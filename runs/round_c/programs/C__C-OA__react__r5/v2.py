"""Sentinel-1 pre/post change mapping on the supplied fixed grid."""
import json
from pathlib import Path
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    county = runner_io_open.get_inputs()['county_mask']
    a, b, x, d, e, y = task['window_transform']
    region = ee.Geometry.Rectangle([x, y + e * task['height'], x + a * task['width'], y], task['crs'], False)
    work = region.buffer(200)
    grid = ee.Projection(task['crs'], task['window_transform'])
    post_raw = ee.Image(task['post_id'])
    pre_raw = ee.Image(task['pre_id'])

    def smooth(image):
        return (ee.Image(image).select(['VV', 'VH']).clip(work)
                .reproject(grid).focal_median(20, 'circle', 'meters'))

    # Limit the temporal stack to the three most recent pre-event acquisitions
    # on this orbit. This keeps synchronous computation small.
    history = (ee.ImageCollection('COPERNICUS/S1_GRD')
               .filterBounds(region)
               .filterDate('2017-08-01', '2017-08-25')
               .filter(ee.Filter.eq('instrumentMode', 'IW'))
               .filter(ee.Filter.eq('relativeOrbitNumber_start', post_raw.get('relativeOrbitNumber_start')))
               .filter(ee.Filter.eq('orbitProperties_pass', post_raw.get('orbitProperties_pass')))
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
               .sort('system:time_start', False).limit(3)
               .select(['VV', 'VH']))
    baseline = smooth(history.median().setDefaultProjection(grid))
    post = smooth(post_raw)
    pre = smooth(pre_raw)
    vv, vh = post.select('VV'), post.select('VH')
    bv, bh = baseline.select('VV'), baseline.select('VH')
    dv, dh = vv.subtract(bv), vh.subtract(bh)

    permanent = (bv.lt(-16).And(bh.lt(-21)).Or(bh.lt(-23))
                 .Or(pre.select('VV').lt(-17).And(pre.select('VH').lt(-22)).And(bv.lt(-14.5))))
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').clip(work).unmask(0).reproject(grid)
    dem = ee.Image('NASA/NASADEM_HGT/001').select('elevation')
    terrain_ok = hand.lte(15).And(ee.Terrain.slope(dem).lt(5))
    cross_water = vh.lt(-20.5).And(dh.lt(-2))
    co_water = vv.lt(-16).And(dv.lt(-2.5)).And(vh.lt(-19))
    mixed_water = vh.lt(-19).And(dh.lt(-4)).And(vv.lt(-12)).And(dv.lt(-1.5))
    lowland_change = hand.lt(4).And(vh.lt(-19)).And(dh.lt(-2.5)).And(vv.lt(-12.5)).And(dv.lt(-1.5))
    seeds = (cross_water.Or(co_water).Or(mixed_water).Or(lowland_change)
             .And(permanent.Not()).And(terrain_ok).unmask(0).clip(work))
    near_seed = seeds.focal_max(50, 'circle', 'meters')
    fringe = vh.lt(-18.5).And(dh.lt(-1.5)).And(vv.lt(-11.5)).And(dv.lt(-0.7))
    windy_fringe = vh.lt(-21).And(dh.lt(-1)).And(vv.lt(-11))
    candidate = (seeds.Or(near_seed.And(fringe.Or(windy_fringe)))
                 .And(permanent.Not()).And(terrain_ok).unmask(0).clip(work))
    # Local support rejects isolated detections without expensive labeling.
    support = candidate.focal_mean(20, 'circle', 'meters').gte(0.23)
    valid = post.select('VV').mask().And(post.select('VH').mask()).And(baseline.select('VV').mask())
    flood = candidate.And(support).rename('flood').toUint8().updateMask(valid).updateMask(county)
    receipt = runner_io_open.save_raster(flood, 'flood')
    result = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization pre/post SAR change detection with local growth and terrain screening',
            'datasets': 'COPERNICUS/S1_GRD; MERIT/Hydro/v1_0_1 hnd; NASA/NASADEM_HGT/001 elevation; supplied county mask',
            'scenes': ('Post-event: ' + task['post_id'] + '; pre-event water check: ' + task['pre_id'] + '; baseline: three most recent dual-polarization IW scenes during 2017-08-01 through 2017-08-24 covering the window and matching the post-event orbit and pass.'),
            'assumptions': 'Flooding produces new dark backscatter and a decrease from the pre-event median. Pre-existing water is excluded using low baseline VV/VH and dark water in the supplied pre-event scene. Moderate edge changes are accepted only close to strong evidence. High HAND and steep terrain are screened out.',
            'limitations': 'Canopy-covered and urban flooding may be missed; rough water and mixed shoreline pixels are ambiguous. Agricultural changes and radar shadow can cause false detections. Coarse HAND is only a broad plausibility constraint. No acquisitions after the target observation are used.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
