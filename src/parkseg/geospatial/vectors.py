"""CRS-preserving raster mask polygonization."""

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import shapes
from shapely.geometry import shape


def mask_to_geodataframe(mask: np.ndarray, *, transform: Affine, crs: str, min_pixels: int = 1, target_crs: str | None = None) -> gpd.GeoDataFrame:
    """Polygonize foreground pixels and preserve/optionally transform the CRS."""
    binary = np.asarray(mask).astype(bool)
    if binary.ndim != 2:
        raise ValueError("Expected a two-dimensional mask.")
    if not crs:
        raise ValueError("A source CRS is required for geospatial polygon output.")
    if min_pixels < 1:
        raise ValueError("min_pixels must be positive.")
    pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
    if pixel_area <= 0:
        raise ValueError("Raster transform must have non-zero pixel area.")
    rows: list[dict[str, object]] = []
    for geometry, value in shapes(binary.astype(np.uint8), mask=binary, transform=transform, connectivity=8):
        if value != 1:
            continue
        polygon = shape(geometry)
        pixel_count = polygon.area / pixel_area
        if pixel_count >= min_pixels:
            rows.append({"pixel_area": round(pixel_count), "geometry": polygon})
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    if target_crs and not frame.empty:
        frame = frame.to_crs(target_crs)
    return frame
