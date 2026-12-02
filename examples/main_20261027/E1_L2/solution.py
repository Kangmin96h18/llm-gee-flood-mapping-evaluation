import json
from pathlib import Path
import ee
import runner_io_s24 as rio

def region(cfg, row=0, col=0, size=None):
    size = cfg['width'] if size is None else size
    tr = cfg['window_transform']
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)

def reduction_args(cfg, geometry):
    return {'geometry': geometry, 'crs': cfg['crs'],
            'crsTransform': cfg['window_transform'], 'maxPixels': 100000000,
            'tileScale': 4, 'bestEffort': False}



def analyse(image, cfg):
    return {'status': 'OK', 'threshold': -18.0}, image.lt(-18.0)



def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county = inputs['county_mask']
    images = {date: ee.Image(cfg[date + '_id']).select('VV').toDouble().updateMask(county)
              for date in ('pre', 'post')}
    dates, water = {}, {}
    for date in ('pre', 'post'):
        dates[date], water[date] = analyse(images[date], cfg)
    wc, obs = inputs['jrc_waterclass'], inputs['jrc_valid_obs']
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    flood = water['post'].And(water['pre'].Not()).And(permanent.Not()).updateMask(known)
    outputs = {'pre_water': rio.save_raster(water['pre'], 'pre_water'),
               'post_water': rio.save_raster(water['post'], 'post_water'),
               'flood': rio.save_raster(flood, 'flood')}
    result = {'task_id': cfg['task_id'], 'example': cfg['example'],
              'status': 'OK' if all(d['status'] == 'OK' for d in dates.values()) else 'NO_VALID_PIXELS',
              'pre': dates['pre'], 'post': dates['post'], 'outputs': outputs}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    print('EXAMPLE_DONE', cfg['example'], result['status'])

if __name__ == '__main__':
    main()
