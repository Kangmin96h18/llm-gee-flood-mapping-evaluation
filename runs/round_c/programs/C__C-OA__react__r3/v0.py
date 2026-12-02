from pathlib import Path
import json
import ee
import runner_io_open


def main():
    task = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = runner_io_open.get_inputs()
    county = inputs['county_mask']
    crs = task['crs']
    transform = task['window_transform']
    projection = ee.Projection(crs, transform)
    a, b, x0, d, e, y0 = transform
    corners = [[x0, y0],
               [x0 + a * task['width'], y0 + d * task['width']],
               [x0 + a * task['width'] + b * task['height'],
                y0 + d * task['width'] + e * task['height']],
               [x0 + b * task['height'], y0 + e * task['height']]]
    region = ee.Geometry.Polygon([corners], proj=crs, geodesic=False)
    work_region = region.buffer(400)
    post_full = ee.Image(task['post_id'])
    post = post_full.select(['VV', 'VH']).clip(work_region)
    before = (ee.ImageCollection('COPERNICUS/S1_GRD')
              .filterBounds(region)
              .filterDate('2017-07-01', '2017-08-25')
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .filter(ee.Filter.eq('relativeOrbitNumber_start',
                                   post_full.get('relativeOrbitNumber_start')))
              .filter(ee.Filter.eq('orbitProperties_pass',
                                   post_full.get('orbitProperties_pass')))
              .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
              .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
              .select(['VV', 'VH']))
    scene_names = before.aggregate_array('system:index').getInfo()
    if not scene_names:
        before = ee.ImageCollection([ee.Image(task['pre_id']).select(['VV', 'VH'])])
        scene_names = [task['pre_id']]

    def spatial_filter(image):
        # Mean intensity, rather than mean log intensity, over a 25 m disk.
        intensity = ee.Image.constant(10).pow(ee.Image(image).divide(10))
        intensity = intensity.setDefaultProjection(projection)
        return (intensity.focal_mean(radius=25, kernelType='circle', units='meters')
                .log10().multiply(10).setDefaultProjection(projection))

    base = spatial_filter(before.median().clip(work_region))
    current = spatial_filter(post)
    recent = spatial_filter(ee.Image(task['pre_id']).select(['VV', 'VH']).clip(work_region))
    pv = current.select('VV')
    ph = current.select('VH')
    bv = base.select('VV')
    bh = base.select('VH')
    dv = pv.subtract(bv)
    dh = ph.subtract(bh)

    # Water present in the dry-period reference is not event inundation.
    # The recent-scene clause catches small or seasonal pre-existing pools.
    prewater = (bv.lt(-16)
                .Or(bh.lt(-22).And(bv.lt(-13)))
                .Or(recent.select('VV').lt(-17)
                    .And(recent.select('VH').lt(-22))))

    strong = (ph.lt(-20).And(dh.lt(-3)).And(pv.lt(-11.5))
              .Or(pv.lt(-15).And(dv.lt(-3)).And(ph.lt(-18))))
    relaxed = (ph.lt(-18.5).And(dh.lt(-2)).And(pv.lt(-11))
               .Or(pv.lt(-13).And(dv.lt(-2.5)).And(ph.lt(-17.5))))
    hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd')
    plausible = hand.unmask(0).lte(12).And(prewater.Not())
    strong = strong.And(plausible)
    relaxed = relaxed.And(plausible)
    # Hysteresis permits mixed shoreline pixels only near definite flood.
    support = strong.unmask(0).focal_max(radius=60, kernelType='circle', units='meters')
    flooded = strong.Or(relaxed.And(support)).unmask(0).clip(work_region)
    flooded = flooded.setDefaultProjection(projection)
    component_size = flooded.selfMask().connectedPixelCount(maxSize=100, eightConnected=True)
    flooded = flooded.And(component_size.unmask(0).gte(8))
    valid = (post.select('VV').mask().And(post.select('VH').mask())
             .And(base.select('VV').mask()).And(base.select('VH').mask()))
    result = (flooded.unmask(0).rename('flood').toUint8()
              .updateMask(valid).updateMask(county))
    receipt = runner_io_open.save_raster(result, 'flood')
    report = {
        'status': 'OK',
        'method': {
            'family': 'Dual-polarization SAR temporal change with intensity thresholds and spatial hysteresis',
            'datasets': 'COPERNICUS/S1_GRD VV and VH; MERIT/Hydro/v1_0_1 hnd; supplied county mask',
            'scenes': 'Post: ' + task['post_id'] + '; immediate pre: ' + task['pre_id']
                      + '; same-relative-orbit July 1-August 24 reference: ' + ', '.join(scene_names),
            'assumptions': 'New open inundation produces low post-event backscatter and a decline relative to the median same-orbit pre-event reference. Pre-existing water is excluded using dark median pre-event VV or jointly dark VV/VH, supplemented by jointly dark immediate-pre-event water. Intensity is spatially averaged over a 25 m disk. Flood seeds require a 3 dB decline; mixed boundary pixels may use weaker changes within 60 m of seeds. Height above drainage above 12 m and components below eight 10 m pixels are rejected.',
            'limitations': 'Dense canopy, urban double-bounce and wind-roughened water can hide inundation. Fixed intensity thresholds can confuse changed smooth land with water. Temporal reference water boundaries, coarse hydrologic terrain, speckle and mixed shoreline pixels introduce uncertainty. No post-cutoff observations or independent flood labels are used.'
        },
        'outputs': {'flood': receipt}
    }
    Path('result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
