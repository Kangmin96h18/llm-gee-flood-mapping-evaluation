import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: compute change-detection threshold from reduction statistics.

    Parameters
    ----------
    n : int >= 0 – number of valid pixels
    sum_d : float – sum of D values
    sum_d2 : float – sum of D squared values
    k : float >= 0 – multiplier for standard deviation

    Returns
    -------
    (status, mean, std, threshold)
    """
    if n <= 0:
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

    # Initialize GEE via helper
    inputs = rio.get_inputs()
    county_mask = inputs['county_mask']
    jrc_wc = inputs['jrc_waterclass']
    jrc_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    wt = cfg['window_transform']
    width = cfg['width']
    height = cfg['height']
    max_pixels = cfg['max_pixels']
    tile_scale = cfg['tile_scale']
    k = cfg['k']

    # Window geometry from frozen affine grid
    left = wt[2]
    top = wt[5]
    right = left + width * wt[0]
    bottom = top + height * wt[4]
    window_geom = ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(crs),
        geodesic=False
    )

    # Load VV (already dB), apply county mask, preserve observation masks
    pre_vv = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county_mask)
    post_vv = ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county_mask)

    # Difference D = post - pre
    D = post_vv.subtract(pre_vv)

    # Build statistics image: [1, D, D^2] all sharing D's mask
    ones = D.multiply(0.0).add(1.0)  # constant 1 with same mask as D
    D_sq = D.pow(2)
    stats_img = ee.Image.cat([
        ones.rename('n'),
        D.rename('sum_d'),
        D_sq.rename('sum_d2')
    ])

    # Single reduceRegion for n, sum_d, sum_d2
    reduction_result = stats_img.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=window_geom,
        crs=crs,
        crsTransform=wt,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False
    ).getInfo()

    n_val = int(reduction_result.get('n', 0) or 0)
    sum_d_val = float(reduction_result.get('sum_d', 0) or 0)
    sum_d2_val = float(reduction_result.get('sum_d2', 0) or 0)

    # Pure function call
    status, mean_val, std_val, threshold_val = cd_threshold(n_val, sum_d_val, sum_d2_val, k)

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    wc_in_123 = jrc_wc.gte(1).And(jrc_wc.lte(3)).unmask(0)
    wc_is_masked = jrc_wc.mask().Not()  # 1 where masked, 0 where unmasked
    obs_positive = jrc_obs.gt(0).unmask(0)
    wc_masked_known = wc_is_masked.And(obs_positive)
    jrc_known = wc_in_123.Or(wc_masked_known)

    # Permanent water: waterClass == 3
    permanent = jrc_wc.eq(3).unmask(0)

    # Flood classification
    if status == 'OK':
        # 1 where D < threshold, 0 otherwise (masked where D masked)
        flood = D.lt(threshold_val)
        # Permanent water → 0
        flood = flood.where(permanent, 0)
        # Mask where JRC is unknown
        flood = flood.updateMask(jrc_known)
    else:
        # n=0: entirely masked image
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export flood
    receipt = rio.save_raster(flood, 'flood')

    # Build result
    result = {
        'status': status,
        'n': n_val,
        'sum_d': sum_d_val if n_val > 0 else 0,
        'sum_d2': sum_d2_val if n_val > 0 else 0,
        'mean': mean_val,
        'std': std_val,
        'threshold': threshold_val,
        'outputs': {'flood': receipt}
    }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8'
    )
    print('DONE', status, 'n=', n_val)


if __name__ == '__main__':
    main()
