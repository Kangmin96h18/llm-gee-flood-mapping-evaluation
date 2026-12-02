# 示例 E1（L2）

逐像元使用固定 −18 dB 阈值，严格小于阈值为水体。

本示例仅使用 W1。get_inputs() / save_raster(image, name) 接口与当前任务相同；实际作答时按当前 task card 导入其指定 helper 文件名。本示例的输入和输出不用于回答当前任务。

## 输入

```json
{
  "gee_project": "YOUR_EE_PROJECT",
  "crs": "EPSG:5070",
  "width": 4096,
  "height": 4096,
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample",
  "county_asset_band": "b1",
  "county_asset_grid": {
    "width": 10167,
    "height": 7444,
    "crs": "EPSG:5070",
    "transform": [
      10,
      0,
      3770,
      0,
      -10,
      788420
    ]
  },
  "county_asset_update_time": "2026-10-22T06:22:56.589942Z",
  "allowed_outputs": [
    "pre_water",
    "post_water",
    "flood"
  ],
  "task_id": "E1_L2",
  "example": "E1",
  "contract": "demonstration",
  "window_transform": [
    10.0,
    0.0,
    8890.0,
    0.0,
    -10.0,
    783300.0
  ],
  "window_offsets_in_parent": {
    "row": 512,
    "col": 512
  }
}
```

## 完整程序

```python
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

```

## 实际运行输出

```json
{
  "task_id": "E1_L2",
  "example": "E1",
  "status": "OK",
  "pre": {
    "status": "OK",
    "threshold": -18.0
  },
  "post": {
    "status": "OK",
    "threshold": -18.0
  },
  "outputs": {
    "pre_water": {
      "name": "pre_water",
      "path": "outputs\\pre_water.tif",
      "status": "completed",
      "sha256": "862b819d7a264efad42c2d1743a51f32696519ebe42a6d9e9bbe5261b1bb1426",
      "width": 4096,
      "height": 4096,
      "crs": "EPSG:5070",
      "transform": [
        10.0,
        0.0,
        8890.0,
        0.0,
        -10.0,
        783300.0
      ],
      "value_counts": {
        "0": 14390339,
        "1": 277183,
        "255": 2109694
      },
      "completed_at": "2026-10-27T12:31:09.198423+00:00"
    },
    "post_water": {
      "name": "post_water",
      "path": "outputs\\post_water.tif",
      "status": "completed",
      "sha256": "ae8c064c8c1b9514829c70129858fcd984bf5f0b2c5722822759491186d7bf1b",
      "width": 4096,
      "height": 4096,
      "crs": "EPSG:5070",
      "transform": [
        10.0,
        0.0,
        8890.0,
        0.0,
        -10.0,
        783300.0
      ],
      "value_counts": {
        "0": 14389518,
        "1": 278004,
        "255": 2109694
      },
      "completed_at": "2026-10-27T12:31:42.066928+00:00"
    },
    "flood": {
      "name": "flood",
      "path": "outputs\\flood.tif",
      "status": "completed",
      "sha256": "bef331929ee478347679013d0edf5c2654279d0079a67532990baf8a78c6eeed",
      "width": 4096,
      "height": 4096,
      "crs": "EPSG:5070",
      "transform": [
        10.0,
        0.0,
        8890.0,
        0.0,
        -10.0,
        783300.0
      ],
      "value_counts": {
        "0": 14463957,
        "1": 203526,
        "2": 39,
        "255": 2109694
      },
      "completed_at": "2026-10-27T12:32:11.060796+00:00"
    }
  }
}
```
