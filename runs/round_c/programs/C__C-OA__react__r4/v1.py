from pathlib import Path
import json
import urllib.error
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    post_raw = ee.Image(task['post_id'])
    transform = task['window_transform']
    x0, y0 = transform[2], transform[5]
    x1 = x0 + task['width'] * transform[0]
    y1 = y0 + task['height'] * transform[4]
    region = ee.Geometry.Rectangle([min(x0,x1), min(y0,y1), max(x0,x1), max(y0,y1)], task['crs'], False)
    grid = ee.Projection(task['crs'], [20,0,x0,0,-20,y0])
    baseline = (ee.ImageCollection('COPERNICUS/S1_GRD')
                .filterBounds(region)
                .filterDate('2017-07-10', '2017-08-25')
                .filter(ee.Filter.eq('relativeOrbitNumber_start', post_raw.get('relativeOrbitNumber_start')))
                .filter(ee.Filter.eq('orbitProperties_pass', post_raw.get('orbitProperties_pass')))
                .filter(ee.Filter.eq('platform_number', 'B'))
                .filter(ee.Filter.eq('instrumentMode', 'IW'))
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
                .select(['VV', 'VH']))
    scene_ids = baseline.aggregate_array('system:index').getInfo()
    if not scene_ids:
        baseline = ee.ImageCollection.fromImages([ee.Image(task['pre_id']).select(['VV','VH'])])
        scene_ids = [task['pre_id']]
    pre = baseline.median().reproject(grid).focal_median(30, 'circle', 'meters')
    post = post_raw.select(['VV', 'VH']).reproject(grid).focal_median(30, 'circle', 'meters')
    pv, ph = pre.select('VV'), pre.select('VH')
    v, h = post.select('VV'), post.select('VH')
    dv, dh = v.subtract(pv), h.subtract(ph)
    permanent = pv.lt(-19).Or(pv.lt(-16).And(ph.lt(-22))).Or(ph.lt(-25))
    slope = ee.Terrain.slope(ee.Image('NASA/NASADEM_HGT/001').select('elevation'))
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').unmask(0)
    suitable = slope.lt(7).And(hand.lt(35))
    core = (v.lt(-14).And(dv.lt(-2.0))
            .Or(h.lt(-19.5).And(dh.lt(-2.0)))
            .Or(h.lt(-17.0).And(dh.lt(-4.5))))
    core = core.And(permanent.Not()).And(suitable).reproject(grid)
    core = core.And(core.selfMask().connectedPixelCount(32, True).gte(3).unmask(0)).reproject(grid)
    nearby = core.focal_max(60, 'circle', 'meters')
    fringe = (h.lt(-18).And(dh.lt(-1.5)).Or(v.lt(-13).And(dv.lt(-1.5))))
    fringe = fringe.And(nearby).And(hand.lt(20))
    emergent = (dv.gt(3.5).And(dh.lt(-2.0)).And(h.lt(-16))
                .And(core.focal_max(120, 'circle', 'meters'))
                .And(hand.lt(12)))
    flood = core.Or(fringe).Or(emergent).And(permanent.Not()).And(suitable).reproject(grid)
    valid = post.mask().reduce(ee.Reducer.min()).And(pre.mask().reduce(ee.Reducer.min()))
    flood = flood.unmask(0).updateMask(valid).updateMask(county).rename('flood').toUint8()
    try:
        receipt = runner_io_open.save_raster(flood, 'flood')
    except urllib.error.HTTPError as exc:
        print(exc.read().decode('utf-8', errors='replace'))
        raise
    result = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization multitemporal SAR change detection with spatial support and terrain screening',
            'datasets': 'COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; MERIT/Hydro/v1_0_1; supplied county mask',
            'scenes': 'Post: ' + task['post_id'] + '; pre-event median: ' + ', '.join(scene_ids),
            'assumptions': 'New inundation usually reduces spatially filtered VV or VH relative to a same-platform, same-orbit pre-event median. Pre-existing water is excluded where median VV is below -19 dB, both VV below -16 and VH below -22 dB, or VH below -25 dB. Flood shorelines and a conservative adjacent emergent-vegetation branch are included; steep or high-HAND locations are screened.',
            'limitations': 'Analysis uses a 20 m intermediate grid, sampled onto the required 10 m grid. Radar shadow and smooth dry surfaces can resemble water. Wind-roughened water, flooded urban areas and dense flooded vegetation can be missed. Terrain is coarser than the output grid; permanent-water exclusion is inferred only from pre-event radar and may omit seasonal or narrow water features.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
