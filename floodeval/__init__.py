"""LLM code-generation evaluation harness for SAR flood-mapping tasks.

Core modules use only the Python standard library and NumPy so they can later be
imported by the flood-mapping-agent backend. Raster I/O (rasterio) and Earth
Engine are imported lazily, only by the modules that need them.
"""

__version__ = "0.1.0"


def _use_rasterio_bundled_proj() -> None:
    """Point PROJ at rasterio's bundled database.

    Some machines (e.g. with PostgreSQL/PostGIS installed) set PROJ_LIB to an older
    proj.db, which makes rasterio fail on EPSG codes. Same fix as the agent backend.
    """
    import importlib.util
    import os
    from pathlib import Path

    spec = importlib.util.find_spec("rasterio")
    if spec is None or spec.origin is None:
        return
    bundled = Path(spec.origin).resolve().parent / "proj_data"
    if (bundled / "proj.db").exists():
        os.environ["PROJ_LIB"] = str(bundled)
        os.environ["PROJ_DATA"] = str(bundled)


_use_rasterio_bundled_proj()
