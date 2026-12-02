# 示例 E3（L2）

固定网格逐块统计有效像元数、严格低于 −18 dB 的水体数和水体比例；无有效像元的比例为 null。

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
  "task_id": "E3_L2",
  "example": "E3",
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
  },
  "block_size": 512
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
    water = image.lt(-18.0)
    pairs = ee.Image.cat(image.multiply(0).add(1).rename('valid'), water.rename('water'))
    tiles = []
    for row in range(0, cfg['height'], 512):
        for col in range(0, cfg['width'], 512):
            sums = pairs.reduceRegion(reducer=ee.Reducer.sum().unweighted(),
                                      **reduction_args(cfg, region(cfg, row, col, 512))).getInfo()
            valid, wet = int(sums.get('valid') or 0), int(sums.get('water') or 0)
            tiles.append({'tile_index': len(tiles), 'valid_pixels': valid, 'water_pixels': wet,
                          'water_fraction': wet / valid if valid else None})
    return {'status': 'OK', 'threshold': -18.0, 'tiles': tiles}, water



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
  "task_id": "E3_L2",
  "example": "E3",
  "status": "OK",
  "pre": {
    "status": "OK",
    "threshold": -18.0,
    "tiles": [
      {
        "tile_index": 0,
        "valid_pixels": 219192,
        "water_pixels": 6520,
        "water_fraction": 0.02974561115369174
      },
      {
        "tile_index": 1,
        "valid_pixels": 49951,
        "water_pixels": 871,
        "water_fraction": 0.017437088346579647
      },
      {
        "tile_index": 2,
        "valid_pixels": 66549,
        "water_pixels": 492,
        "water_fraction": 0.007393048731010233
      },
      {
        "tile_index": 3,
        "valid_pixels": 109489,
        "water_pixels": 1249,
        "water_fraction": 0.011407538656851374
      },
      {
        "tile_index": 4,
        "valid_pixels": 163932,
        "water_pixels": 2113,
        "water_fraction": 0.012889490764463314
      },
      {
        "tile_index": 5,
        "valid_pixels": 261104,
        "water_pixels": 3075,
        "water_fraction": 0.01177691647772535
      },
      {
        "tile_index": 6,
        "valid_pixels": 262144,
        "water_pixels": 2968,
        "water_fraction": 0.011322021484375
      },
      {
        "tile_index": 7,
        "valid_pixels": 242026,
        "water_pixels": 4450,
        "water_fraction": 0.01838645434787998
      },
      {
        "tile_index": 8,
        "valid_pixels": 262144,
        "water_pixels": 5250,
        "water_fraction": 0.02002716064453125
      },
      {
        "tile_index": 9,
        "valid_pixels": 262144,
        "water_pixels": 6552,
        "water_fraction": 0.024993896484375
      },
      {
        "tile_index": 10,
        "valid_pixels": 262144,
        "water_pixels": 5393,
        "water_fraction": 0.020572662353515625
      },
      {
        "tile_index": 11,
        "valid_pixels": 262144,
        "water_pixels": 6599,
        "water_fraction": 0.025173187255859375
      },
      {
        "tile_index": 12,
        "valid_pixels": 262144,
        "water_pixels": 6973,
        "water_fraction": 0.026599884033203125
      },
      {
        "tile_index": 13,
        "valid_pixels": 262144,
        "water_pixels": 4777,
        "water_fraction": 0.018222808837890625
      },
      {
        "tile_index": 14,
        "valid_pixels": 262144,
        "water_pixels": 5977,
        "water_fraction": 0.022800445556640625
      },
      {
        "tile_index": 15,
        "valid_pixels": 262144,
        "water_pixels": 3795,
        "water_fraction": 0.014476776123046875
      },
      {
        "tile_index": 16,
        "valid_pixels": 244317,
        "water_pixels": 2410,
        "water_fraction": 0.009864233761874942
      },
      {
        "tile_index": 17,
        "valid_pixels": 262144,
        "water_pixels": 3765,
        "water_fraction": 0.014362335205078125
      },
      {
        "tile_index": 18,
        "valid_pixels": 262144,
        "water_pixels": 8764,
        "water_fraction": 0.0334320068359375
      },
      {
        "tile_index": 19,
        "valid_pixels": 262144,
        "water_pixels": 4349,
        "water_fraction": 0.016590118408203125
      },
      {
        "tile_index": 20,
        "valid_pixels": 262144,
        "water_pixels": 3950,
        "water_fraction": 0.01506805419921875
      },
      {
        "tile_index": 21,
        "valid_pixels": 262144,
        "water_pixels": 4408,
        "water_fraction": 0.016815185546875
      },
      {
        "tile_index": 22,
        "valid_pixels": 262144,
        "water_pixels": 3554,
        "water_fraction": 0.01355743408203125
      },
      {
        "tile_index": 23,
        "valid_pixels": 262144,
        "water_pixels": 2164,
        "water_fraction": 0.0082550048828125
      },
      {
        "tile_index": 24,
        "valid_pixels": 167353,
        "water_pixels": 2649,
        "water_fraction": 0.015828816931874542
      },
      {
        "tile_index": 25,
        "valid_pixels": 262144,
        "water_pixels": 6766,
        "water_fraction": 0.02581024169921875
      },
      {
        "tile_index": 26,
        "valid_pixels": 262144,
        "water_pixels": 4044,
        "water_fraction": 0.0154266357421875
      },
      {
        "tile_index": 27,
        "valid_pixels": 262144,
        "water_pixels": 9396,
        "water_fraction": 0.0358428955078125
      },
      {
        "tile_index": 28,
        "valid_pixels": 262144,
        "water_pixels": 5257,
        "water_fraction": 0.020053863525390625
      },
      {
        "tile_index": 29,
        "valid_pixels": 262144,
        "water_pixels": 2487,
        "water_fraction": 0.009487152099609375
      },
      {
        "tile_index": 30,
        "valid_pixels": 262144,
        "water_pixels": 4203,
        "water_fraction": 0.016033172607421875
      },
      {
        "tile_index": 31,
        "valid_pixels": 262144,
        "water_pixels": 3377,
        "water_fraction": 0.012882232666015625
      },
      {
        "tile_index": 32,
        "valid_pixels": 86112,
        "water_pixels": 668,
        "water_fraction": 0.00775733927907841
      },
      {
        "tile_index": 33,
        "valid_pixels": 262144,
        "water_pixels": 4661,
        "water_fraction": 0.017780303955078125
      },
      {
        "tile_index": 34,
        "valid_pixels": 262144,
        "water_pixels": 13551,
        "water_fraction": 0.051692962646484375
      },
      {
        "tile_index": 35,
        "valid_pixels": 262144,
        "water_pixels": 11870,
        "water_fraction": 0.04528045654296875
      },
      {
        "tile_index": 36,
        "valid_pixels": 262144,
        "water_pixels": 11030,
        "water_fraction": 0.04207611083984375
      },
      {
        "tile_index": 37,
        "valid_pixels": 262144,
        "water_pixels": 2725,
        "water_fraction": 0.010395050048828125
      },
      {
        "tile_index": 38,
        "valid_pixels": 262144,
        "water_pixels": 3224,
        "water_fraction": 0.012298583984375
      },
      {
        "tile_index": 39,
        "valid_pixels": 262144,
        "water_pixels": 5531,
        "water_fraction": 0.021099090576171875
      },
      {
        "tile_index": 40,
        "valid_pixels": 12549,
        "water_pixels": 19,
        "water_fraction": 0.0015140648657263527
      },
      {
        "tile_index": 41,
        "valid_pixels": 253757,
        "water_pixels": 2725,
        "water_fraction": 0.010738620018364025
      },
      {
        "tile_index": 42,
        "valid_pixels": 262144,
        "water_pixels": 11426,
        "water_fraction": 0.04358673095703125
      },
      {
        "tile_index": 43,
        "valid_pixels": 262144,
        "water_pixels": 3456,
        "water_fraction": 0.01318359375
      },
      {
        "tile_index": 44,
        "valid_pixels": 262144,
        "water_pixels": 1981,
        "water_fraction": 0.007556915283203125
      },
      {
        "tile_index": 45,
        "valid_pixels": 262144,
        "water_pixels": 2842,
        "water_fraction": 0.01084136962890625
      },
      {
        "tile_index": 46,
        "valid_pixels": 262144,
        "water_pixels": 5512,
        "water_fraction": 0.021026611328125
      },
      {
        "tile_index": 47,
        "valid_pixels": 262144,
        "water_pixels": 3127,
        "water_fraction": 0.011928558349609375
      },
      {
        "tile_index": 48,
        "valid_pixels": 0,
        "water_pixels": 0,
        "water_fraction": null
      },
      {
        "tile_index": 49,
        "valid_pixels": 184294,
        "water_pixels": 3332,
        "water_fraction": 0.01807980726447958
      },
      {
        "tile_index": 50,
        "valid_pixels": 262144,
        "water_pixels": 7852,
        "water_fraction": 0.0299530029296875
      },
      {
        "tile_index": 51,
        "valid_pixels": 262144,
        "water_pixels": 2625,
        "water_fraction": 0.010013580322265625
      },
      {
        "tile_index": 52,
        "valid_pixels": 262144,
        "water_pixels": 2146,
        "water_fraction": 0.00818634033203125
      },
      {
        "tile_index": 53,
        "valid_pixels": 262144,
        "water_pixels": 1658,
        "water_fraction": 0.00632476806640625
      },
      {
        "tile_index": 54,
        "valid_pixels": 262144,
        "water_pixels": 3009,
        "water_fraction": 0.011478424072265625
      },
      {
        "tile_index": 55,
        "valid_pixels": 262144,
        "water_pixels": 1861,
        "water_fraction": 0.007099151611328125
      },
      {
        "tile_index": 56,
        "valid_pixels": 0,
        "water_pixels": 0,
        "water_fraction": null
      },
      {
        "tile_index": 57,
        "valid_pixels": 57702,
        "water_pixels": 1870,
        "water_fraction": 0.03240788880801359
      },
      {
        "tile_index": 58,
        "valid_pixels": 228427,
        "water_pixels": 4898,
        "water_fraction": 0.02144229885258748
      },
      {
        "tile_index": 59,
        "valid_pixels": 262144,
        "water_pixels": 3610,
        "water_fraction": 0.01377105712890625
      },
      {
        "tile_index": 60,
        "valid_pixels": 262144,
        "water_pixels": 4434,
        "water_fraction": 0.01691436767578125
      },
      {
        "tile_index": 61,
        "valid_pixels": 262144,
        "water_pixels": 8643,
        "water_fraction": 0.032970428466796875
      },
      {
        "tile_index": 62,
        "valid_pixels": 262144,
        "water_pixels": 4891,
        "water_fraction": 0.018657684326171875
      },
      {
        "tile_index": 63,
        "valid_pixels": 262144,
        "water_pixels": 3409,
        "water_fraction": 0.013004302978515625
      }
    ]
  },
  "post": {
    "status": "OK",
    "threshold": -18.0,
    "tiles": [
      {
        "tile_index": 0,
        "valid_pixels": 219192,
        "water_pixels": 1684,
        "water_fraction": 0.007682762144603818
      },
      {
        "tile_index": 1,
        "valid_pixels": 49951,
        "water_pixels": 219,
        "water_fraction": 0.004384296610678465
      },
      {
        "tile_index": 2,
        "valid_pixels": 66549,
        "water_pixels": 307,
        "water_fraction": 0.004613142195975898
      },
      {
        "tile_index": 3,
        "valid_pixels": 109489,
        "water_pixels": 1132,
        "water_fraction": 0.01033893815817114
      },
      {
        "tile_index": 4,
        "valid_pixels": 163932,
        "water_pixels": 1610,
        "water_fraction": 0.009821145352951224
      },
      {
        "tile_index": 5,
        "valid_pixels": 261104,
        "water_pixels": 1538,
        "water_fraction": 0.005890373184631411
      },
      {
        "tile_index": 6,
        "valid_pixels": 262144,
        "water_pixels": 2313,
        "water_fraction": 0.008823394775390625
      },
      {
        "tile_index": 7,
        "valid_pixels": 242026,
        "water_pixels": 4152,
        "water_fraction": 0.017155181674696107
      },
      {
        "tile_index": 8,
        "valid_pixels": 262144,
        "water_pixels": 2331,
        "water_fraction": 0.008892059326171875
      },
      {
        "tile_index": 9,
        "valid_pixels": 262144,
        "water_pixels": 2990,
        "water_fraction": 0.01140594482421875
      },
      {
        "tile_index": 10,
        "valid_pixels": 262144,
        "water_pixels": 2200,
        "water_fraction": 0.008392333984375
      },
      {
        "tile_index": 11,
        "valid_pixels": 262144,
        "water_pixels": 3123,
        "water_fraction": 0.011913299560546875
      },
      {
        "tile_index": 12,
        "valid_pixels": 262144,
        "water_pixels": 5615,
        "water_fraction": 0.021419525146484375
      },
      {
        "tile_index": 13,
        "valid_pixels": 262144,
        "water_pixels": 6121,
        "water_fraction": 0.023349761962890625
      },
      {
        "tile_index": 14,
        "valid_pixels": 262144,
        "water_pixels": 5177,
        "water_fraction": 0.019748687744140625
      },
      {
        "tile_index": 15,
        "valid_pixels": 262144,
        "water_pixels": 2482,
        "water_fraction": 0.00946807861328125
      },
      {
        "tile_index": 16,
        "valid_pixels": 244317,
        "water_pixels": 799,
        "water_fraction": 0.003270341400721194
      },
      {
        "tile_index": 17,
        "valid_pixels": 262144,
        "water_pixels": 2874,
        "water_fraction": 0.01096343994140625
      },
      {
        "tile_index": 18,
        "valid_pixels": 262144,
        "water_pixels": 6708,
        "water_fraction": 0.0255889892578125
      },
      {
        "tile_index": 19,
        "valid_pixels": 262144,
        "water_pixels": 3146,
        "water_fraction": 0.01200103759765625
      },
      {
        "tile_index": 20,
        "valid_pixels": 262144,
        "water_pixels": 3316,
        "water_fraction": 0.0126495361328125
      },
      {
        "tile_index": 21,
        "valid_pixels": 262144,
        "water_pixels": 2690,
        "water_fraction": 0.01026153564453125
      },
      {
        "tile_index": 22,
        "valid_pixels": 262144,
        "water_pixels": 3988,
        "water_fraction": 0.0152130126953125
      },
      {
        "tile_index": 23,
        "valid_pixels": 262144,
        "water_pixels": 4806,
        "water_fraction": 0.01833343505859375
      },
      {
        "tile_index": 24,
        "valid_pixels": 167353,
        "water_pixels": 799,
        "water_fraction": 0.0047743392708825055
      },
      {
        "tile_index": 25,
        "valid_pixels": 262144,
        "water_pixels": 10720,
        "water_fraction": 0.0408935546875
      },
      {
        "tile_index": 26,
        "valid_pixels": 262144,
        "water_pixels": 9192,
        "water_fraction": 0.035064697265625
      },
      {
        "tile_index": 27,
        "valid_pixels": 262144,
        "water_pixels": 9766,
        "water_fraction": 0.03725433349609375
      },
      {
        "tile_index": 28,
        "valid_pixels": 262144,
        "water_pixels": 5567,
        "water_fraction": 0.021236419677734375
      },
      {
        "tile_index": 29,
        "valid_pixels": 262144,
        "water_pixels": 3791,
        "water_fraction": 0.014461517333984375
      },
      {
        "tile_index": 30,
        "valid_pixels": 262144,
        "water_pixels": 3947,
        "water_fraction": 0.015056610107421875
      },
      {
        "tile_index": 31,
        "valid_pixels": 262144,
        "water_pixels": 2731,
        "water_fraction": 0.010417938232421875
      },
      {
        "tile_index": 32,
        "valid_pixels": 86112,
        "water_pixels": 10582,
        "water_fraction": 0.1228864734299517
      },
      {
        "tile_index": 33,
        "valid_pixels": 262144,
        "water_pixels": 20272,
        "water_fraction": 0.07733154296875
      },
      {
        "tile_index": 34,
        "valid_pixels": 262144,
        "water_pixels": 14214,
        "water_fraction": 0.05422210693359375
      },
      {
        "tile_index": 35,
        "valid_pixels": 262144,
        "water_pixels": 7489,
        "water_fraction": 0.028568267822265625
      },
      {
        "tile_index": 36,
        "valid_pixels": 262144,
        "water_pixels": 4842,
        "water_fraction": 0.01847076416015625
      },
      {
        "tile_index": 37,
        "valid_pixels": 262144,
        "water_pixels": 2077,
        "water_fraction": 0.007923126220703125
      },
      {
        "tile_index": 38,
        "valid_pixels": 262144,
        "water_pixels": 2248,
        "water_fraction": 0.008575439453125
      },
      {
        "tile_index": 39,
        "valid_pixels": 262144,
        "water_pixels": 3604,
        "water_fraction": 0.0137481689453125
      },
      {
        "tile_index": 40,
        "valid_pixels": 12549,
        "water_pixels": 3,
        "water_fraction": 0.0002390628735357399
      },
      {
        "tile_index": 41,
        "valid_pixels": 253757,
        "water_pixels": 5887,
        "water_fraction": 0.023199360017654685
      },
      {
        "tile_index": 42,
        "valid_pixels": 262144,
        "water_pixels": 11433,
        "water_fraction": 0.043613433837890625
      },
      {
        "tile_index": 43,
        "valid_pixels": 262144,
        "water_pixels": 3279,
        "water_fraction": 0.012508392333984375
      },
      {
        "tile_index": 44,
        "valid_pixels": 262144,
        "water_pixels": 1822,
        "water_fraction": 0.00695037841796875
      },
      {
        "tile_index": 45,
        "valid_pixels": 262144,
        "water_pixels": 2692,
        "water_fraction": 0.0102691650390625
      },
      {
        "tile_index": 46,
        "valid_pixels": 262144,
        "water_pixels": 4210,
        "water_fraction": 0.01605987548828125
      },
      {
        "tile_index": 47,
        "valid_pixels": 262144,
        "water_pixels": 3085,
        "water_fraction": 0.011768341064453125
      },
      {
        "tile_index": 48,
        "valid_pixels": 0,
        "water_pixels": 0,
        "water_fraction": null
      },
      {
        "tile_index": 49,
        "valid_pixels": 184294,
        "water_pixels": 1947,
        "water_fraction": 0.010564641279694401
      },
      {
        "tile_index": 50,
        "valid_pixels": 262144,
        "water_pixels": 4584,
        "water_fraction": 0.017486572265625
      },
      {
        "tile_index": 51,
        "valid_pixels": 262144,
        "water_pixels": 3032,
        "water_fraction": 0.011566162109375
      },
      {
        "tile_index": 52,
        "valid_pixels": 262144,
        "water_pixels": 6065,
        "water_fraction": 0.023136138916015625
      },
      {
        "tile_index": 53,
        "valid_pixels": 262144,
        "water_pixels": 12065,
        "water_fraction": 0.046024322509765625
      },
      {
        "tile_index": 54,
        "valid_pixels": 262144,
        "water_pixels": 3420,
        "water_fraction": 0.0130462646484375
      },
      {
        "tile_index": 55,
        "valid_pixels": 262144,
        "water_pixels": 1265,
        "water_fraction": 0.004825592041015625
      },
      {
        "tile_index": 56,
        "valid_pixels": 0,
        "water_pixels": 0,
        "water_fraction": null
      },
      {
        "tile_index": 57,
        "valid_pixels": 57702,
        "water_pixels": 1127,
        "water_fraction": 0.01953138539392049
      },
      {
        "tile_index": 58,
        "valid_pixels": 228427,
        "water_pixels": 2879,
        "water_fraction": 0.012603588892731594
      },
      {
        "tile_index": 59,
        "valid_pixels": 262144,
        "water_pixels": 3245,
        "water_fraction": 0.012378692626953125
      },
      {
        "tile_index": 60,
        "valid_pixels": 262144,
        "water_pixels": 7574,
        "water_fraction": 0.02889251708984375
      },
      {
        "tile_index": 61,
        "valid_pixels": 262144,
        "water_pixels": 6706,
        "water_fraction": 0.02558135986328125
      },
      {
        "tile_index": 62,
        "valid_pixels": 262144,
        "water_pixels": 5264,
        "water_fraction": 0.02008056640625
      },
      {
        "tile_index": 63,
        "valid_pixels": 262144,
        "water_pixels": 3258,
        "water_fraction": 0.01242828369140625
      }
    ]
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
      "completed_at": "2026-10-27T12:35:31.934732+00:00"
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
      "completed_at": "2026-10-27T12:36:15.137924+00:00"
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
      "completed_at": "2026-10-27T12:36:38.793789+00:00"
    }
  }
}
```
