import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: compute change detection threshold from sufficient statistics.

    Args:
        n: integer count of valid pixels (>= 0).
        sum_d: finite sum of differences.
        sum_d2: finite sum of squared differences.
        k: finite non-negative multiplier.

    Returns:
        Tuple (status, mean, std, threshold).
        For n > 0: ('OK', mean, std, threshold) with numeric values.
        For n == 0: ('NO_VALID_PIXELS', None, None, None).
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

    inputs = rio.get_inputs()
    county_mask = inputs['county_mask']
    jrc_waterclass = inputs['jrc_waterclass']
    jrc_valid_obs = inputs['jrc_valid_obs']

    crs = cfg['crs']
    tr = cfg['window_transform']
    width = cfg['width']
    height = cfg['height']
    max_pixels = cfg['max_pixels']
    tile_scale = cfg['tile_scale']
    k = cfg['k']

    # Build the full-window rectangle from the frozen affine grid
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]  # tr[4] is negative

    geometry = ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(crs),
        geodesic=False
    )

    # Load Sentinel-1 scenes, select VV (already dB), convert to double
    pre_img = ee.Image(cfg['pre_id']).select('VV').toDouble()
    post_img = ee.Image(cfg['post_id']).select('VV').toDouble()

    # Apply county mask (preserves observation masks)
    pre_masked = pre_img.updateMask(county_mask)
    post_masked = post_img.updateMask(county_mask)

    # Difference D = post - pre (in dB)
    diff = post_masked.subtract(pre_masked).rename('D')

    # D squared
    d_sq = diff.pow(2).rename('D2')

    # Two-band image for statistics
    stats_img = diff.addBands(d_sq)

    # Single reduceRegion: count and sum (both unweighted) over both bands
    # Must make sum unweighted BEFORE combining with count (which is inherently unweighted)
    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum().unweighted(), '', False
    )

    stats_result = stats_img.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=crs,
        crsTransform=tr,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False
    ).getInfo()

    n = int(stats_result.get('D_count') or 0)
    sum_d = float(stats_result.get('D_sum') or 0.0)
    sum_d2 = float(stats_result.get('D2_sum') or 0.0)

    # Call the pure function
    status, mean_val, std_val, threshold_val = cd_threshold(n, sum_d, sum_d2, k)

    # Build flood classification image
    if status == 'OK':
        wc = jrc_waterclass
        obs = jrc_valid_obs

        # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
        cond1 = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))  # masked where wc masked
        cond2 = wc.mask().Not().And(obs.unmask(0).gt(0))
        jrc_known = cond1.unmask(0).Or(cond2.unmask(0))

        # Permanent water: waterClass == 3
        permanent_water = wc.eq(3).unmask(0)

        # Classification: 1 iff D < threshold AND not permanent water; else 0
        is_flood = diff.lt(threshold_val)
        flood_val = is_flood.And(permanent_water.Not()).toInt()

        # Valid mask: both VV present (already in diff mask) AND JRC known
        valid_mask = diff.mask().And(jrc_known)

        flood = flood_val.updateMask(valid_mask)
    else:
        # n=0: entirely masked image
        flood = ee.Image.constant(0).toInt().updateMask(ee.Image.constant(0))

    # Export flood through helper
    receipt = rio.save_raster(flood, 'flood')

    # Build result.json
    if status == 'OK':
        result = {
            'status': status,
            'n': n,
            'sum_d': sum_d,
            'sum_d2': sum_d2,
            'mean': mean_val,
            'std': std_val,
            'threshold': threshold_val,
            'outputs': {
                'flood': receipt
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
                'flood': receipt
            }
        }

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False),
        encoding='utf-8'
    )

    print('DONE', status, 'n=', n)


if __name__ == '__main__':
    main()
