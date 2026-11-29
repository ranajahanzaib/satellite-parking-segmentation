"""Channel normalization derived only from training samples."""

from collections.abc import Iterable

import numpy as np


def compute_channel_statistics(samples: Iterable[tuple[np.ndarray, str]], *, channels: int) -> dict[str, object]:
    """Compute per-channel population mean/std from a lazy stream of RGB/NIR arrays."""
    sums = np.zeros(channels, dtype=np.float64)
    sums_sq = np.zeros(channels, dtype=np.float64)
    pixels = 0
    sample_count = 0
    for image, split in samples:
        if split != "train":
            raise ValueError("Normalization statistics must use training samples only.")
        array = np.asarray(image)
        if array.ndim == 2:
            array = array[..., None]
        if array.ndim != 3 or array.shape[-1] != channels:
            raise ValueError(f"Expected H×W×{channels} channels, received {array.shape}.")
        values = array.astype(np.float64)
        if np.issubdtype(array.dtype, np.integer):
            values /= np.iinfo(array.dtype).max
        flat = values.reshape(-1, channels)
        sums += flat.sum(axis=0)
        sums_sq += np.square(flat).sum(axis=0)
        pixels += len(flat)
        sample_count += 1
    if pixels == 0:
        raise ValueError("At least one training pixel is required.")
    mean = sums / pixels
    variance = np.maximum(sums_sq / pixels - np.square(mean), 0)
    return {"channels": channels, "mean": mean.tolist(), "std": np.sqrt(variance).tolist(), "pixel_count": pixels, "sample_count": sample_count, "source_split": "train"}


def normalize_image(image: np.ndarray, statistics: dict[str, object]) -> np.ndarray:
    source = np.asarray(image)
    array = source.astype(np.float32)
    if array.ndim == 2:
        array = array[..., None]
    if np.issubdtype(source.dtype, np.integer):
        array /= np.iinfo(source.dtype).max
    mean = np.asarray(statistics["mean"], dtype=np.float32)
    std = np.asarray(statistics["std"], dtype=np.float32)
    if array.shape[-1] != len(mean) or len(std) != len(mean):
        raise ValueError("Image channel count does not match normalization statistics.")
    scale = np.where(std > 0, std, 1.0)
    return (array - mean) / scale
