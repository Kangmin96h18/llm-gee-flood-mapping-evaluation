import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: compute change detection threshold.

    Parameters: integer n>=0, finite sums, finite k>=0.
    Returns (status, mean, std, threshold).
    """
    if n == 0:
        return ('NO_VALID_PIXELS', None, None, None)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return ('OK', mean, std, threshold)


def main():
    cfg = json.loads(Path('task.json').read_text(encoding='utf-8'))
    inputs = rio.get_inputs()
    county_mask = inputs['county_mask']
    jrc_waterclass = inputs['jrc_waterclass']
    jrc_valid_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    wt = cfg['window_transform']
    width = cfg['width']
    height = cfg['height']
    max_pixels = cfg['max_pixels']
    tile_scale = cfg['tile_scale']
    k = cfg['k']

    # Construct axis-aligned window rectangle from frozen affine grid
    xmin = wt[2]
    ymax = wt[5]
    xmax = xmin + width * wt[0]
    ymin = ymax + height * wt[4]
    rect = ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(crs),
        geodesic=False
    )

    # Load Sentinel-1 scenes, select VV (already dB), convert to double
    pre_vv = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post_vv = ee.Image(cfg['post_id']).select('VV').toDouble()

    # Apply county mask to restrict to county pixels
    pre_vv_county = pre_vv.updateMask(county_mask)
    post_vv_county = post_vv.updateMask(county_mask)

    # D = post - pre; masked where outside county, pre masked, or post masked
    d = post_vv_county.subtract(pre_vv_county)

    # Build stats image: n (count), sum_d, sum_d2
    n_band = d.multiply(0).add(1).rename('n')
    sum_d_band = d.rename('sum_d')
    sum_d2_band = d.multiply(d).rename('sum_d2')
    stats_image = ee.Image.cat([n_band, sum_d_band, sum_d2_band])

    # Single reduceRegion over full window
    reduction_result = stats_image.reduceRegion(
        reducer=ee.Reducer.sum().unweighted(),
        geometry=rect,
        crs=crs,
        crsTransform=wt,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False
    ).getInfo()

    n = int(reduction_result.get('n') or 0)
    sum_d = float(reduction_result.get('sum_d') or 0.0)
    sum_d2 = float(reduction_result.get('sum_d2') or 0.0)

    # Call pure function
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    # JRC processing
    wc = jrc_waterclass
    obs = jrc_valid_obs

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    wc_eq1 = wc.eq(1).unmask(0)
    wc_eq2 = wc.eq(2).unmask(0)
    wc_eq3 = wc.eq(3).unmask(0)
    wc_in_123 = wc_eq1.Or(wc_eq2).Or(wc_eq3)
    wc_is_masked = wc.mask().Not()
    obs_gt0 = obs.gt(0).unmask(0)
    jrc_known = wc_in_123.Or(wc_is_masked.And(obs_gt0)).unmask(0)

    # Permanent water: waterClass == 3
    permanent = wc.eq(3).unmask(0)

    if status == 'OK':
        # Classify: 1 if D < threshold AND not permanent water, 0 otherwise
        # Masked where either VV masked (inherited from d) or JRC unknown
        is_flood = d.lt(threshold).And(permanent.Not())
        flood_image = is_flood.updateMask(jrc_known)
    else:
        # n=0: entirely masked county image
        flood_image = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    # Export flood raster
    flood_receipt = rio.save_raster(flood_image, 'flood')

    # Build result.json
    if status == 'OK':
        result = {
            'status': status,
            'n': n,
            'sum_d': sum_d,
            'sum_d2': sum_d2,
            'mean': mean,
            'std': std,
            'threshold': threshold,
            'outputs': {
                'flood': flood_receipt
            }
        }
    else:
        result = {
            'status': status,
            'n': 0,
            'sum_d': 0,
            'sum_d2': 0,
            'mean': None,
            'std': None,
            'threshold': None,
            'outputs': {
                'flood': flood_receipt
            }
        }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False),
        encoding='utf-8'
    )
    print('DONE', status)


if __name__ == '__main__':
    main()
