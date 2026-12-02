import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function for change detection threshold.

    Args:
        n: integer >= 0, number of valid pixels.
        sum_d: finite sum of D values.
        sum_d2: finite sum of D squared values.
        k: finite >= 0, standard-deviation multiplier.

    Returns:
        Tuple (status, mean, std, threshold).
        For n>0: ('OK', float, float, float).
        For n==0: ('NO_VALID_PIXELS', None, None, None).
    """
    if n == 0:
        return ('NO_VALID_PIXELS', None, None, None)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return ('OK', mean, std, threshold)


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))

    inputs = rio.get_inputs()
    county_mask = inputs['county_mask']
    jrc_waterclass = inputs['jrc_waterclass']
    jrc_valid_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    wt = cfg['window_transform']
    width = cfg['width']
    height = cfg['height']
    k = cfg['k']
    max_pixels = cfg['max_pixels']
    tile_scale = cfg['tile_scale']

    # Window geometry from frozen affine grid
    left = wt[2]
    top = wt[5]
    right = left + width * wt[0]
    bottom = top + height * wt[4]
    rect = ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(crs),
        geodesic=False
    )

    # Load Sentinel-1 scenes, select VV (already dB), convert to double
    pre_vv = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post_vv = ee.Image(cfg['post_id']).select('VV').toDouble()

    # Apply county mask preserving observation masks
    pre_masked = pre_vv.updateMask(county_mask)
    post_masked = post_vv.updateMask(county_mask)

    # D = post - pre (masked where either VV is masked or outside county)
    d_img = post_masked.subtract(pre_masked)
    d2_img = d_img.pow(2)

    # Build stats image: constant 1 (for count), D, D^2
    ones = ee.Image.constant(1).updateMask(d_img.mask())
    stats_img = ee.Image.cat([ones, d_img, d2_img]).rename(['ones', 'D', 'D2'])

    # Single reduceRegion: nonweighted sum on each band
    reducer = ee.Reducer.sum().unweighted()
    stats_result = stats_img.reduceRegion(
        reducer=reducer,
        geometry=rect,
        crs=crs,
        crsTransform=wt,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False
    ).getInfo()

    n = int(stats_result.get('ones') or 0)
    sum_d = float(stats_result.get('D') or 0)
    sum_d2 = float(stats_result.get('D2') or 0)

    # Pure function call
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    in_123 = jrc_waterclass.gte(1).And(jrc_waterclass.lte(3)).unmask(0)
    wc_is_masked = jrc_waterclass.mask().Not()
    obs_pos = jrc_valid_obs.gt(0).unmask(0)
    jrc_known = in_123.Or(wc_is_masked.And(obs_pos))

    # Permanent water: waterClass == 3
    permanent_water = jrc_waterclass.eq(3).unmask(0)

    # Flood classification
    if status == 'OK':
        # 1 where D < threshold, 0 otherwise; masked where D is masked
        flood = d_img.lt(threshold)
        # Permanent water pixels become 0 (only where JRC known)
        flood = flood.where(permanent_water.And(jrc_known), 0)
        # Mask pixels where JRC is unknown
        flood = flood.updateMask(jrc_known)
    else:
        # n=0: entirely masked county image
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export flood raster via helper
    flood_receipt = rio.save_raster(flood, 'flood')

    # Build result.json
    result = {
        'status': status,
        'n': n,
        'sum_d': sum_d if n > 0 else 0,
        'sum_d2': sum_d2 if n > 0 else 0,
        'mean': mean,
        'std': std,
        'threshold': threshold,
        'outputs': {
            'flood': flood_receipt
        }
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')
    print('DONE', status)


if __name__ == '__main__':
    main()
