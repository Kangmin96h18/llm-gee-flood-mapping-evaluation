import os
"""Harris W0 洪水制图；固定日期、研究窗口与优化参数。"""

PROJECT = os.environ.get("EARTH_ENGINE_PROJECT", "YOUR_EE_PROJECT")
CRS = "EPSG:5070"
TRANSFORM = [10, 0, 49850, 0, -10, 788420]
WIDTH = HEIGHT = 4096
BOUNDS = [49850, 747460, 90810, 788420]
PRE_ID = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
POST_ID = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
REQUESTED_COUNTY_ID = os.environ.get("HARRIS_REQUESTED_COUNTY_ID", "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_w0_county_10m")
COUNTY_ID = os.environ.get("HARRIS_COUNTY_ID", "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample")
MIN_COMPONENT = 8
INPUT_NODATA = -9999.0


def pixel_grid(row=0, col=0, height=HEIGHT, width=WIDTH):
    return {
        "dimensions": {"width": width, "height": height},
        "affineTransform": {
            "scaleX": 10, "shearX": 0, "translateX": TRANSFORM[2] + col * TRANSFORM[0],
            "shearY": 0, "scaleY": -10, "translateY": TRANSFORM[5] + row * TRANSFORM[4],
        },
        "crsCode": CRS,
    }
