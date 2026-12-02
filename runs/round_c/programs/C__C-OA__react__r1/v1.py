from pathlib import Path
import json
import sys
import urllib.error
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    t = task['window_transform']
    x0, y0 = t[2], t[5]
    x1, y1 = x0 + t[0]*task['width'], y0 + t[4]*task['height']
    region = ee.Geometry.Rectangle([min(x0,x1), min(y0,y1), max(x0,x1), max(y0,y1)], task['crs'], False)
    area = region.buffer(200)
    grid = ee.Projection(task['crs'], t)
    raw_post = ee.Image(task['post_id'])
    coll = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region)
        .filterDate('2017-07-20', '2017-08-25')
        .filter(ee.Filter.eq('relativeOrbitNumber_start', raw_post.get('relativeOrbitNumber_start')))
        .filter(ee.Filter.eq('orbitProperties_pass', raw_post.get('orbitProperties_pass')))
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .select(['VV', 'VH']))
    baseline = (coll.median().setDefaultProjection(raw_post.select('VV').projection())
                .clip(area).focal_median(20, 'circle', 'meters'))
    post = raw_post.select(['VV', 'VH']).clip(area).focal_median(20, 'circle', 'meters')
    vv, vh = post.select('VV'), post.select('VH')
    bv, bh = baseline.select('VV'), baseline.select('VH')
    dv, dh = vv.subtract(bv), vh.subtract(bh)
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').resample('bilinear')
    gentle = ee.Terrain.slope(ee.Image('NASA/NASADEM_HGT/001').select('elevation')).lt(7)
    existing = bv.lt(-15).And(bh.lt(-21.5))
    open_core = vv.lt(-14).And(vh.lt(-21)).And(dv.lt(-1.5).Or(dh.lt(-2.5)))
    open_core = open_core.Or(vv.lt(-12).And(vh.lt(-18)).And(dv.lt(-3)).And(dh.lt(-2)))
    open_core = open_core.Or(vv.lt(-10).And(vh.lt(-20)).And(dh.lt(-3.5)).And(dv.lt(-1.5)))
    open_core = open_core.And(gentle).And(hand.lt(12))
    vegetation = bh.gt(-20).And(bv.lt(-6))
    bounce_core = dv.gt(3).And(dv.subtract(dh).gt(2.5)).And(vegetation).And(hand.lt(4)).And(gentle)
    seed = open_core.Or(bounce_core).And(existing.Not()).unmask(0).clip(area).reproject(grid)
    near_seed = seed.focal_max(40, 'circle', 'meters')
    open_edge = vv.lt(-12).And(vh.lt(-19)).And(dv.lt(-1.4)).And(dh.lt(-1.5)).And(hand.lt(8)).And(gentle)
    bounce_edge = dv.gt(2).And(dv.subtract(dh).gt(1.8)).And(vegetation).And(hand.lt(4)).And(gentle)
    candidate = seed.Or(open_edge.Or(bounce_edge).And(near_seed)).And(existing.Not()).unmask(0).clip(area).reproject(grid)
    support = candidate.selfMask().connectedPixelCount(16, True).unmask(0)
    flood = candidate.And(support.gte(10)).rename('flood').toUint8()
    valid = post.mask().reduce(ee.Reducer.min()).And(baseline.mask().reduce(ee.Reducer.min()))
    flood = flood.updateMask(valid).updateMask(county)
    try:
        receipt = runner_io_open.save_raster(flood, 'flood')
    except urllib.error.HTTPError as exc:
        print(exc.read().decode('utf-8', errors='replace'), file=sys.stderr)
        raise
    result = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization temporal SAR change: open-water darkening and vegetation double-bounce',
            'datasets': 'COPERNICUS/S1_GRD VV and VH; MERIT/Hydro/v1_0_1 drainage height; NASA/NASADEM_HGT/001 slope; supplied county mask',
            'scenes': 'Post: '+task['post_id']+'; reference: dual-polarization IW scenes from 2017-07-20 through 2017-08-24 on the same relative orbit and pass.',
            'assumptions': 'The pre-event temporal median represents unflooded conditions. Pre-existing water is excluded wherever median reference VV is below -15 dB and VH below -21.5 dB. New water causes radar darkening or enhanced VV relative to VH in low-lying vegetation; weak edge evidence is admitted only near strong changes.',
            'limitations': 'Dense canopy and urban geometry can hide floods. Wind-roughened water, vegetation or soil-moisture changes, radar shadow and coarse drainage heights can cause errors. Thresholds are physical heuristics rather than externally calibrated labels.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
