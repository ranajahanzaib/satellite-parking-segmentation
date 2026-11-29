# Post-processing

The library includes morphology-based binary-mask refinement, normalized predictive entropy, connected-component object metrics, and standalone pixel-space boundary metrics. These utilities are not integrated into model inference, benchmark reporting, or interactive failure analysis. SegFormer logits may be lower resolution than the source raster; inference resizes predictions to the tile dimensions before writing output.
