import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
  if isinstance(n, bool) or not isinstance(n, int) or n < 0:
    raise ValueError('n must be an integer >= 0')
  sum_d_f = float(sum_d)
  sum_d2_f = float(sum_d2)
  k_f = float(k)
  if not (
      math.isfinite(sum_d_f) and math.isfinite(sum_d2_f) and math.isfinite(k_f)
  ):
    raise ValueError('sums and k must be finite')
  if k_f < 0:
    raise ValueError('k must be >= 0')
  if n == 0:
    return {
        'status': 'NO_VALID_PIXELS',
        'mean': None,
        'std': None,
        'threshold': None,
    }
  mean = sum_d_f / n
  var = sum_d2_f / n - mean**2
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
  left = float(tr[2])
  top = float(tr[5])
  right = left + w * float(tr[0])
  bottom = top + h * float(tr[4])
  x_min, x_max = (left, right) if left <= right else (right, left)
  y_min, y_max = (bottom, top) if bottom <= top else (top, bottom)
  return ee.Geometry.Rectangle(
      [x_min, y_min, x_max, y_max],
      proj=ee.Projection(cfg['crs']),
      geodesic=False,
  )


def reduction_args(cfg, geometry):
  return {
      'geometry': geometry,
      'crs': cfg['crs'],
      'crsTransform': cfg['window_transform'],
      'maxPixels': int(cfg.get('max_pixels', 100000000)),
      'tileScale': int(cfg.get('tile_scale', 4)),
      'bestEffort': False,
  }


def main():
  cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
  inputs = rio.get_inputs()
  county = inputs['county_mask']

  pre = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
  post = ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county)

  d = post.subtract(pre).toDouble().rename('d')
  d2 = d.multiply(d).toDouble().rename('d2')
  stats_img = ee.Image.cat(d, d2)

  reducer = (
      ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted()
  )
  raw_stats = stats_img.reduceRegion(
      reducer=reducer, **reduction_args(cfg, window_rectangle(cfg))
  ).getInfo()

  n = int(round(raw_stats.get('d_count') or 0))
  if n > 0:
    sum_d = float(raw_stats.get('d_sum') or 0.0)
    sum_d2 = float(raw_stats.get('d2_sum') or 0.0)
  else:
    sum_d = 0
    sum_d2 = 0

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

  if cd_res['status'] == 'OK' and cd_res['threshold'] is not None:
    threshold = float(cd_res['threshold'])
    flood = (
        d.lt(threshold)
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
    )
  else:
    flood = ee.Image(0).updateMask(ee.Image(0))

  flood_receipt = rio.save_raster(flood, 'flood')
  outputs = {'flood': flood_receipt}

  status = cd_res['status']
  if status == 'OK' and flood_receipt.get('status') != 'completed':
    raise RuntimeError('Flood raster export did not complete')

  result = {
      'status': status,
      'n': int(n),
      'sum_d': sum_d if n > 0 else 0,
      'sum_d2': sum_d2 if n > 0 else 0,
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
