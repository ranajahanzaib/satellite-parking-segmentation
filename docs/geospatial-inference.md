# Geospatial inference

Run `uv run parkseg infer INPUT --checkpoint CHECKPOINT --mask-output MASK.tif --probability-output PROBABILITY.tif` to run windowed model inference on raster files readable by Rasterio. The command preserves the input CRS and affine transform, writes binary and probability GeoTIFFs, marks nodata pixels, reads configurable one-based bands, and uses overlap-weighted tile blending with a configurable threshold. Scratch accumulators are disk-backed. A JSON sidecar records the checkpoint checksum, source metadata and inference parameters. Inputs without a CRS remain image-space outputs with no CRS assigned.

`parkseg.geospatial.vectors.mask_to_geodataframe` polygonizes a supplied mask when an explicit source CRS exists. It reports pixel-area counts after accounting for affine pixel size. COG creation, vector serialization, resumable inference and asynchronous progress/cancellation remain unimplemented. Do not treat image-space masks as georeferenced geometry.
