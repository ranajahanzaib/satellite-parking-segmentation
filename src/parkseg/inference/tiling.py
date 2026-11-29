"""Overlap-aware probability stitching and large-raster inference."""

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class InferenceCancelled(RuntimeError):
    """Raised by a progress callback when a local inference job is cancelled."""


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    """Return deterministic tile offsets with complete edge coverage."""
    if length < 1 or tile_size < 1 or overlap < 0 or overlap >= tile_size:
        raise ValueError("Expected positive lengths and 0 <= overlap < tile_size.")
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def blend_probability_tiles(image_shape: tuple[int, int], tiles: Iterable[tuple[int, int, np.ndarray]]) -> np.ndarray:
    """Average overlapping H×W probability tiles into one image-sized array."""
    height, width = image_shape
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive.")
    sums = np.zeros((height, width), dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.uint32)
    for y, x, probability in tiles:
        patch = np.asarray(probability, dtype=np.float64)
        if patch.ndim != 2 or not np.all(np.isfinite(patch)):
            raise ValueError("Each probability tile must be a finite 2D array.")
        if np.any((patch < 0) | (patch > 1)):
            raise ValueError("Probability values must be in [0, 1].")
        y0, x0 = max(0, y), max(0, x)
        y1, x1 = min(height, y + patch.shape[0]), min(width, x + patch.shape[1])
        if y0 >= y1 or x0 >= x1:
            continue
        source = patch[y0 - y:y1 - y, x0 - x:x1 - x]
        sums[y0:y1, x0:x1] += source
        weights[y0:y1, x0:x1] += 1
    if np.any(weights == 0):
        raise ValueError("Tiled predictions do not cover every output pixel.")
    return (sums / weights).astype(np.float32)


def run_raster_inference(
    input_path: Path,
    checkpoint_path: Path | None,
    output_mask_path: Path,
    output_probability_path: Path,
    *,
    bands: tuple[int, ...] | None = None,
    scales: tuple[float, ...] | None = None,
    tile_size: int = 512,
    overlap: int = 64,
    threshold: float = 0.5,
    device: str | None = None,
    model_id: str | None = None,
    model=None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Predict a raster incrementally and write CRS-preserving mask/probability GeoTIFFs.

    Accumulators are disk-backed so city-scale rasters do not require multiple
    full-size float arrays in memory. A missing CRS remains missing in outputs.
    """
    import rasterio
    import torch
    import torch.nn.functional as F
    from rasterio.windows import Window

    if tile_size < 32 or tile_size % 32:
        raise ValueError("tile_size must be a multiple of 32 and at least 32.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be in [0, tile_size).")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1].")
    if output_mask_path.resolve() == output_probability_path.resolve():
        raise ValueError("Mask and probability outputs must use different paths.")
    if input_path.resolve() in {output_mask_path.resolve(), output_probability_path.resolve()}:
        raise ValueError("Inference outputs must not overwrite the source raster.")
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    output_probability_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    if model is None:
        if checkpoint_path is None:
            raise ValueError("A checkpoint is required unless a model is injected for testing.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_id = model_id or checkpoint.get("model_id")
        if not model_id:
            raise ValueError("The checkpoint must record its model_id or one must be supplied.")
        from parkseg.models.registry import build_segformer
        model = build_segformer(model_id, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
    model = model.to(resolved_device).eval()
    checkpoint_sha256 = None
    if checkpoint_path is not None:
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as checkpoint_file:
            for block in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(block)
        checkpoint_sha256 = digest.hexdigest()

    completed = 0
    has_crs = False
    source_metadata: dict[str, object] = {}
    with rasterio.open(input_path) as source:
        has_crs = source.crs is not None
        source_metadata = {
            "width": source.width,
            "height": source.height,
            "count": source.count,
            "dtypes": list(source.dtypes),
            "crs": source.crs.to_string() if source.crs else None,
            "transform": list(source.transform),
            "nodata": source.nodata,
            "coordinate_space": "geospatial" if source.crs else "image",
        }
        channel_count = int(getattr(model, "config", None).num_channels) if getattr(model, "config", None) is not None else (len(bands) if bands else 3)
        selected_bands = bands or tuple(range(1, channel_count + 1))
        if len(selected_bands) != channel_count:
            raise ValueError(f"Model expects {channel_count} bands, received {len(selected_bands)}.")
        if not selected_bands or any(index < 1 or index > source.count for index in selected_bands):
            raise ValueError(f"Selected band indices must be in [1, {source.count}].")
        if scales is not None and (len(scales) != channel_count or any(scale <= 0 for scale in scales)):
            raise ValueError("Provide one positive scale per model input band.")
        channel_scales = scales or tuple(
            float(np.iinfo(np.dtype(source.dtypes[index - 1])).max) if np.issubdtype(np.dtype(source.dtypes[index - 1]), np.integer) else 1.0
            for index in selected_bands
        )
        y_starts = tile_starts(source.height, tile_size, overlap)
        x_starts = tile_starts(source.width, tile_size, overlap)
        total = len(y_starts) * len(x_starts)
        blend_weights = np.maximum(np.hanning(tile_size + 2)[1:-1, None] * np.hanning(tile_size + 2)[None, 1:-1], 1e-3).astype(np.float32)
        profile = source.profile.copy()
        profile.update(driver="GTiff", count=1, tiled=True, blockxsize=256, blockysize=256, compress="deflate")
        height, width = source.height, source.width
        with TemporaryDirectory(prefix="parkseg-infer-", dir=output_probability_path.parent) as scratch:
            sums = np.memmap(Path(scratch) / "sum.f32", mode="w+", dtype=np.float32, shape=(height, width))
            weights = np.memmap(Path(scratch) / "weight.f32", mode="w+", dtype=np.float32, shape=(height, width))
            sums[:] = 0
            weights[:] = 0
            for y in y_starts:
                for x in x_starts:
                    actual_width = min(tile_size, width - x)
                    actual_height = min(tile_size, height - y)
                    window = Window(x, y, actual_width, actual_height)
                    raster = source.read(selected_bands, window=window, masked=True)
                    tile_valid = ~np.any(np.ma.getmaskarray(raster), axis=0)
                    raw = np.asarray(np.ma.filled(raster, 0), dtype=np.float32)
                    normalized = raw / np.asarray(channel_scales, dtype=np.float32)[:, None, None]
                    if actual_height < tile_size or actual_width < tile_size:
                        normalized = np.pad(normalized, ((0, 0), (0, tile_size - actual_height), (0, tile_size - actual_width)), mode="edge")
                    inputs = torch.from_numpy(np.ascontiguousarray(normalized[None])).to(resolved_device)
                    with torch.inference_mode():
                        logits = model(pixel_values=inputs).logits
                        logits = F.interpolate(logits, size=(tile_size, tile_size), mode="bilinear", align_corners=False)
                        probability = logits.softmax(dim=1)[0, 1].float().cpu().numpy()[:actual_height, :actual_width]
                    local_weights = blend_weights[:actual_height, :actual_width] * tile_valid
                    sums[y:y + actual_height, x:x + actual_width] += probability * local_weights
                    weights[y:y + actual_height, x:x + actual_width] += local_weights
                    completed += 1
                    if progress:
                        progress(completed, total)
            sums.flush()
            weights.flush()
            if not np.any(weights > 0):
                raise ValueError("The raster has no valid pixels in the selected input bands.")
            output_profile = profile.copy()
            output_profile.update(dtype="float32", nodata=-1.0)
            mask_profile = profile.copy()
            mask_profile.update(dtype="uint8", nodata=255)
            valid_pixels = 0
            with rasterio.open(output_probability_path, "w", **output_profile) as probability_out, rasterio.open(output_mask_path, "w", **mask_profile) as mask_out:
                tags = {
                    "PARKSEG_MODEL_ID": model_id or "injected",
                    "PARKSEG_THRESHOLD": str(threshold),
                    "PARKSEG_INPUT_BANDS": ",".join(map(str, selected_bands)),
                    "PARKSEG_CHANNEL_SCALES": ",".join(map(str, channel_scales)),
                    "PARKSEG_TILE_SIZE": str(tile_size),
                    "PARKSEG_OVERLAP": str(overlap),
                    "PARKSEG_CHECKPOINT_SHA256": checkpoint_sha256 or "unavailable",
                }
                if source.crs is None:
                    tags["PARKSEG_COORDINATE_SPACE"] = "image"
                probability_out.update_tags(**tags)
                mask_out.update_tags(**tags)
                for _, write_window in probability_out.block_windows(1):
                    row_off, col_off = int(write_window.row_off), int(write_window.col_off)
                    row_end, col_end = row_off + int(write_window.height), col_off + int(write_window.width)
                    denominator = np.asarray(weights[row_off:row_end, col_off:col_end])
                    valid = denominator > 0
                    values = np.full(denominator.shape, -1, dtype=np.float32)
                    values[valid] = np.asarray(sums[row_off:row_end, col_off:col_end])[valid] / denominator[valid]
                    classes = np.full(denominator.shape, 255, dtype=np.uint8)
                    classes[valid] = (values[valid] >= threshold).astype(np.uint8)
                    probability_out.write(values, 1, window=write_window)
                    mask_out.write(classes, 1, window=write_window)
                    valid_pixels += int(valid.sum())
    result = {
        "status": "completed",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "model_id": model_id or "injected",
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_sha256": checkpoint_sha256,
        "input": str(input_path),
        "source_metadata": source_metadata,
        "mask_output": str(output_mask_path),
        "probability_output": str(output_probability_path),
        "bands": list(selected_bands),
        "tile_size": tile_size,
        "overlap": overlap,
        "tiles_processed": completed,
        "valid_pixels": valid_pixels,
        "crs_preserved": True,
        "georeferenced": has_crs,
        "device": str(resolved_device),
        "threshold": threshold,
    }
    metadata_path = output_probability_path.with_suffix(output_probability_path.suffix + ".json")
    result["metadata_output"] = str(metadata_path)
    metadata_path.write_text(json.dumps(result, indent=2) + "\n")
    return result
