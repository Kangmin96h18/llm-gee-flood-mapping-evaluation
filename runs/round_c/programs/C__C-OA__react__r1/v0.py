from pathlib import Path
import json
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    transform = task['window_transform']
    x0, y0 = transform[2], transform[5]
    x1 = x0 + transform[0] * task['width']
    y1 = y0 + transform[4] * task['height']
    region = ee.Geometry.Rectangle([min(x0,x1), min(y0,y1), max(x0,x1), max(y0,y1)], task['crs'], False)
    grid = ee.Projection(task['crs'], transform)
    raw_post = ee.Image(task['post_id'])
    baseline_collection = (ee.ImageCollection('COPERNICUS/S1_GRD')
        .filterBounds(region)
        .filterDate('2017-07-20', '2017-08-25')
        .filter(ee.Filter.eq('relativeOrbitNumber_start', raw_post.get('relativeOrbitNumber_start')))
        .filter(ee.Filter.eq('orbitProperties_pass', raw_post.get('orbitProperties_pass')))
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .select(['VV', 'VH']))
    baseline = (baseline_collection.median()
        .setDefaultProjection(raw_post.select('VV').projection())
        .focal_median(20, 'circle', 'meters'))
    post = raw_post.select(['VV', 'VH']).focal_median(20, 'circle', 'meters')
    vv, vh = post.select('VV'), post.select('VH')
    bv, bh = baseline.select('VV'), baseline.select('VH')
    dv, dh = vv.subtract(bv), vh.subtract(bh)
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').resample('bilinear')
    dem = ee.Image('NASA/NASADEM_HGT/001').select('elevation')
    gentle = ee.Terrain.slope(dem).lt(7)

    # Stable dark water in the dry reference is never counted as new flooding.
    existing_water = bv.lt(-15).And(bh.lt(-21.5))
    open_core = (vv.lt(-14).And(vh.lt(-21)).And(dv.lt(-1.5).Or(dh.lt(-2.5))))
    open_core = open_core.Or(vv.lt(-12).And(vh.lt(-18)).And(dv.lt(-3)).And(dh.lt(-2)))
    open_core = open_core.Or(vv.lt(-10).And(vh.lt(-20)).And(dh.lt(-3.5)).And(dv.lt(-1.5)))
    open_core = open_core.And(gentle).And(hand.lt(12))

    # Flooded woody vegetation can brighten in VV rather than becoming dark.
    # Require a differential co-polarized increase and a low drainage height.
    vegetation = bh.gt(-20).And(bv.lt(-6))
    bounce_core = (dv.gt(3).And(dv.subtract(dh).gt(2.5))
        .And(vegetation).And(hand.lt(4)).And(gentle))
    seed = open_core.Or(bounce_core).And(existing_water.Not()).unmask(0).reproject(grid)

    # Admit weaker mixed-edge evidence only in a small neighborhood of strong evidence.
    near_seed = seed.focal_max(40, 'circle', 'meters')
    open_edge = (vv.lt(-12).And(vh.lt(-19)).And(dv.lt(-1.4)).And(dh.lt(-1.5))
        .And(hand.lt(8)).And(gentle))
    bounce_edge = (dv.gt(2).And(dv.subtract(dh).gt(1.8)).And(vegetation)
        .And(hand.lt(4)).And(gentle))
    candidate = (seed.Or(open_edge.Or(bounce_edge).And(near_seed))
        .And(existing_water.Not()).unmask(0).reproject(grid))
    # Remove tiny isolated radar anomalies without converting classified zeros to unknown.
    support = candidate.selfMask().connectedPixelCount(128, True).unmask(0)
    flood = candidate.And(support.gte(10)).rename('flood').toUint8()
    valid = post.mask().reduce(ee.Reducer.min()).And(baseline.mask().reduce(ee.Reducer.min()))
    flood = flood.updateMask(valid).updateMask(county)
    receipt = runner_io_open.save_raster(flood, 'flood')
    result = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization temporal SAR change with open-water and vegetation double-bounce branches',
            'datasets': 'COPERNICUS/S1_GRD VV and VH; MERIT/Hydro/v1_0_1 drainage height; NASA/NASADEM_HGT/001 slope; supplied county mask',
            'scenes': 'Post: ' + task['post_id'] + '; reference: all dual-polarization IW scenes from 2017-07-20 through 2017-08-24 on the same relative orbit and pass as the post scene.',
            'assumptions': 'The pre-event temporal median represents unflooded conditions. Pre-existing water is excluded wherever median reference VV is below -15 dB and VH is below -21.5 dB. New water is inferred from darkening, or from enhanced VV relative to VH in low-lying vegetation; weak edge evidence must be adjacent to strong changes.',
            'limitations': 'Radar cannot fully resolve flooding beneath dense canopy or among buildings. Wind-roughened water, changes in vegetation or soil moisture, radar shadow, and coarse drainage heights can cause omissions or false detections. Thresholds are physical heuristics, not externally calibrated labels.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
