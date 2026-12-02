from pathlib import Path
import json
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    post_raw = ee.Image(task['post_id'])
    pre_raw = ee.Image(task['pre_id'])
    # Same-satellite, same-orbit dry observations provide a stable local reference.
    reference_ids = [
        'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170725T122204_20170725T122234_006644_00BAFB_303E',
        'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170806T122205_20170806T122235_006819_00C006_6D40',
        task['pre_id']
    ]
    reference = (ee.ImageCollection.fromImages([ee.Image(s).select(['VV','VH']) for s in reference_ids])
        .median().setDefaultProjection(pre_raw.select('VV').projection()))
    # Small boxcar filters are inexpensive and suppress single-look anomalies.
    post = post_raw.select(['VV','VH']).focal_mean(20, 'square', 'meters')
    pre = reference.focal_mean(20, 'square', 'meters')
    vv, vh = post.select('VV'), post.select('VH')
    bv, bh = pre.select('VV'), pre.select('VH')
    dv, dh = vv.subtract(bv), vh.subtract(bh)
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd')
    existing_water = bv.lt(-15).And(bh.lt(-21.5))
    open_flood = vv.lt(-14).And(vh.lt(-21)).And(dv.lt(-1.5).Or(dh.lt(-2.5)))
    open_flood = open_flood.Or(vv.lt(-12).And(vh.lt(-18)).And(dv.lt(-3)).And(dh.lt(-2)))
    open_flood = open_flood.Or(vv.lt(-10).And(vh.lt(-20)).And(dh.lt(-3.5)).And(dv.lt(-1.5)))
    open_flood = open_flood.And(hand.lt(12))
    # Co-polarized enhancement without a matching cross-polarized enhancement
    # is evidence for water-trunk double bounce in low-lying vegetation.
    woody_flood = (dv.gt(3).And(dv.subtract(dh).gt(2.5))
        .And(bh.gt(-20)).And(bv.lt(-6)).And(hand.lt(4)))
    candidate = open_flood.Or(woody_flood).And(existing_water.Not())
    flood = candidate.rename('flood').toUint8().updateMask(county)
    try:
        receipt = runner_io_open.save_raster(flood, 'flood')
    except Exception as exc:
        detail = str(exc)
        if hasattr(exc, 'read'):
            detail += ' ' + exc.read().decode('utf-8', errors='replace')
        result = {
            'status': 'CANNOT_COMPLETE',
            'method': {
                'family': 'Dual-polarization temporal radar change',
                'datasets': 'COPERNICUS/S1_GRD and MERIT/Hydro/v1_0_1; supplied county mask',
                'scenes': 'Post '+task['post_id']+'; pre-event S1B scenes 2017-07-25, 2017-08-06 and 2017-08-18.',
                'assumptions': 'Pre-existing water is excluded using a dark-water test on the pre-event temporal median (VV below -15 dB and VH below -21.5 dB).',
                'limitations': 'Synchronous raster computation could not be completed: '+detail
            },
            'outputs': {}
        }
    else:
        result = {
            'status': 'OK',
            'method': {
                'family': 'Dual-polarization temporal radar change with open-water and flooded-vegetation branches',
                'datasets': 'COPERNICUS/S1_GRD VV and VH; MERIT/Hydro/v1_0_1 drainage height; supplied county mask',
                'scenes': 'Post '+task['post_id']+'; pre-event same-satellite same-orbit scenes: '+', '.join(reference_ids),
                'assumptions': 'The median of three dry reference scenes represents pre-event land conditions. Pre-existing water is excluded wherever reference VV is below -15 dB and VH below -21.5 dB. New inundation is inferred from darkening or from disproportionate VV enhancement in low-drainage-height vegetation.',
                'limitations': 'Floods under dense canopy and in built areas may be missed. Wind, vegetation changes, soil moisture and coarse drainage heights may cause errors. Small spatial averaging suppresses speckle but blurs narrow floods. Thresholds are heuristic, with no external training labels.'
            },
            'outputs': {'flood': receipt}
        }
    Path('result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
