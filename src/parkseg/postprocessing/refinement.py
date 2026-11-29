"""Configurable morphology and connected-component filtering."""

import numpy as np
from scipy import ndimage


def refine_binary_mask(mask: np.ndarray, *, opening_radius: int = 0, closing_radius: int = 0, min_component_pixels: int = 0) -> np.ndarray:
    """Refine a binary mask; all radius and area operations are in pixel units."""
    refined = np.asarray(mask).astype(bool)
    if refined.ndim != 2:
        raise ValueError("Expected a two-dimensional binary mask.")
    for radius, operation in ((opening_radius, ndimage.binary_opening), (closing_radius, ndimage.binary_closing)):
        if radius < 0:
            raise ValueError("Morphology radii must be non-negative.")
        if radius:
            yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
            refined = operation(refined, structure=(xx * xx + yy * yy) <= radius * radius)
    if min_component_pixels < 0:
        raise ValueError("Minimum component area must be non-negative.")
    if min_component_pixels:
        labels, count = ndimage.label(refined)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        keep = sizes >= min_component_pixels
        keep[0] = False
        refined = keep[labels]
    return refined
