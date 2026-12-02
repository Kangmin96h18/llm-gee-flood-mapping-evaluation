from pathlib import Path
import json
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    county = runner_io_open.get_inputs()['county_mask']
    crs = task['crs']
    transform = task['window_transform']
    projection = ee.Projection(crs, transform)
    a, b, x0, d, e, y0 = transform
    w, h = task['width'], task['height']
    corners = [[x0, y0], [x0+a*w, y0+d*w],
               [x0+a*w+b*h, y0+d*w+e*h], [x0+b*h, y0+e*h]]
    region = ee.Geometry.Polygon([corners], proj=crs, geodesic=False)
    work = region.buffer(250)
    full = ee.Image(task['post_id'])
    post = full.select(['VV', 'VH']).clip(work)
    before = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region)
              .filterDate('2017-07-01', '2017-08-25')
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .filter(ee.Filter.eq('platform_number', 'B'))
              .filter(ee.Filter.eq('relativeOrbitNumber_start', full.get('relativeOrbitNumber_start')))
              .filter(ee.Filter.eq('orbitProperties_pass', full.get('orbitProperties_pass')))
              .select(['VV', 'VH']))
    scenes = before.aggregate_array('system:index').getInfo()

    def smooth(image):
        power = ee.Image(image).multiply(0.23025850929940458).exp()
        return (power.setDefaultProjection(projection)
                .focal_mean(25, 'circle', 'meters').log10().multiply(10)
                .setDefaultProjection(projection))

    current = smooth(post)
    base = smooth(before.median().clip(work))
    pv, ph = current.select('VV'), current.select('VH')
    bv, bh = base.select('VV'), base.select('VH')
    dv, dh = pv.subtract(bv), ph.subtract(bh)
    prewater = bv.lt(-16).Or(bh.lt(-22).And(bv.lt(-13)))
    plausible = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').unmask(0).lte(12).And(prewater.Not())
    strong = (ph.lt(-20).And(dh.lt(-3)).And(pv.lt(-11.5))
              .Or(pv.lt(-15).And(dv.lt(-3)).And(ph.lt(-18)))).And(plausible)
    relaxed = (ph.lt(-18.5).And(dh.lt(-2)).And(pv.lt(-11))
               .Or(pv.lt(-13).And(dv.lt(-2.5)).And(ph.lt(-17.5)))).And(plausible)
    support = strong.unmask(0).focal_max(60, 'circle', 'meters')
    flood = strong.Or(relaxed.And(support)).unmask(0).clip(work).setDefaultProjection(projection)
    neighborhood = flood.focal_mean(15, 'square', 'meters')
    flood = flood.And(neighborhood.gte(0.25))
    valid = post.mask().reduce(ee.Reducer.min()).And(base.mask().reduce(ee.Reducer.min()))
    output = flood.unmask(0).rename('flood').toUint8().updateMask(valid).updateMask(county)
    method = {
        'family': 'Dual-polarization SAR change detection with spatial hysteresis',
        'datasets': 'COPERNICUS/S1_GRD VV and VH; MERIT/Hydro/v1_0_1 hnd; supplied county mask',
        'scenes': 'Post: '+task['post_id']+'; pre-event same-orbit Sentinel-1B median: '+', '.join(scenes),
        'assumptions': 'Flooded open land becomes dark in VV or VH and declines relative to a July-August pre-event median. Pre-existing water is excluded where median pre-event VV is below -16 dB or VH below -22 dB with VV below -13 dB. Intensities are averaged over a 25 m disk. Strong changes seed the map; weaker changes are retained only within 60 m of seeds. Height above drainage must be at most 12 m. A small neighborhood filter suppresses isolated detections.',
        'limitations': 'Vegetation and buildings obscure water. Wind, changing smooth fields, pre-event water-boundary errors and coarse hydrologic terrain can cause errors. No independent labels or observations after the supplied post-event scene are used.'
    }
    try:
        receipt = runner_io_open.save_raster(output, 'flood')
        report = {'status': 'OK', 'method': method, 'outputs': {'flood': receipt}}
    except Exception as exc:
        detail = str(exc)
        if hasattr(exc, 'read'):
            try:
                detail += ': ' + exc.read().decode('utf-8', errors='replace')
            except Exception:
                pass
        print(detail)
        method['limitations'] += ' The synchronous export could not be completed: ' + detail
        report = {'status': 'CANNOT_COMPLETE', 'method': method, 'outputs': {}}
    Path('result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
