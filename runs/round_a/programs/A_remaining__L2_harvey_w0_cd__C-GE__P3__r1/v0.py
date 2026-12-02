import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
  n_int = int(n)
  if n_int < 0:
    raise ValueError('n must be >= 0')
  sum_d_f = float(sum_d)
  sum_d2_f = float(sum_d2)
  k_f = float(k)
  if not (
      math.isfinite(sum_d_f) and math.isfinite(sum_d2_f) and math.isfinite(k_f)
  ):
    raise ValueError('sums and k must be finite')
  if k_f < 0:
    raise ValueError('k must be >= 0')
  if n_int == 0:
    return {
        'status': 'NO_VALID_PIXELS',
        'mean': None,
        'std': None,
        'threshold': None,
    }
  mean = sum_d_f / n_int
  var = sum_d2_f / n_int - mean**2
  std = math.sqrt(max(var, 0.0))
  threshold = mean - k_f * std
  return {
      'status': 'OK',
      'mean': float(mean),
      'std': float(std),
      'threshold': float(threshold),
  }


def window_rectangle(cfg):
  tr = cfg['window_transform']
  w = int(cfg['width'])
  h = int(cfg['height'])
  left = tr[2]
  top = tr[5]
  right = left + w * tr[0]
  bottom = top + h * tr[4]
  return ee.Geometry.Rectangle(
      [left, bottom, right, top],
      proj=ee.Projection(cfg['crs']),
      geodesic=False,
  )


def reduction_args(cfg, geometry):
  return {
      'geometry': geometry,
      'crs': cfg['crs'],
      'crsTransform': cfg['window_transform'],
      'maxPixels': int(cfg['max_pixels']),
      'tileScale': int(cfg['tile_scale']),
      'bestEffort': False,
  }


def main():
  cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
  inputs = rio.get_inputs()
  county = inputs['county_mask']

  pre_vv = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
  post_vv = ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county)

  diff = post_vv.subtract(pre_vv).toDouble().rename('d')
  diff2 = diff.multiply(diff).toDouble().rename('d2')
  stats_img = ee.Image.cat(diff, diff2)

  reducer = (
      ee.Reducer.count()
      .unweighted()
      .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
  )
  raw_stats = stats_img.reduceRegion(
      reducer=reducer, **reduction_args(cfg, window_rectangle(cfg))
  ).getInfo()

  n = int(raw_stats.get('d_count') or 0)
  if n == 0:
    sum_d = 0
    sum_d2 = 0
  else:
    sum_d = float(raw_stats.get('d_sum') or 0.0)
    sum_d2 = float(raw_stats.get('d2_sum') or 0.0)

  k = float(cfg['k'])
  cd_res = cd_threshold(n, sum_d, sum_d2, k)

  wc = inputs['jrc_waterclass']
  obs = inputs['jrc_valid_obs']
  known = (
      wc.eq(1)
      .Or(wc.eq(2))
      .Or(wc.eq(3))
      .unmask(0)
      .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
  )
  permanent = wc.eq(3).unmask(0)

  threshold = cd_res['threshold']
  if cd_res['status'] == 'OK' and threshold is not None:
    flood = diff.lt(threshold).And(permanent.Not()).updateMask(known)
  else:
    flood = (
        ee.Image.constant(0).updateMask(ee.Image.constant(0)).updateMask(county)
    )

  flood_receipt = rio.save_raster(flood, 'flood')
  outputs = {'flood': flood_receipt}

  status = cd_res['status']
  if status == 'OK' and flood_receipt.get('status') != 'completed':
    raise RuntimeError('Flood raster export did not complete successfully')

  result = {
      'status': status,
      'n': n,
      'sum_d': sum_d,
      'sum_d2': sum_d2,
      'mean': cd_res['mean'],
      'std': cd_res['std'],
      'threshold': cd_res['threshold'],
      'outputs': outputs,
  }
  Path('result.json').write_text(
      json.dumps(result, allow_nan=False, indent=2), encoding='utf-8'
  )


if __name__ == '__main__':
  main()
