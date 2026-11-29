# Training guide

## First smoke run

Acquire and prepare local samples, then run:

```bash
uv run parkseg data download --limit 8 --split train
uv run parkseg data prepare --split train
uv run parkseg train --smoke --size 64
```

The smoke workflow initializes a B0 SegFormer from scratch, performs one optimizer update using one real source training row and calculates validation loss and pixel metrics on a second row. It records the device, sample positions, step count, checkpoint and JSON report under `artifacts/`. This is a wiring check, not a trained model or benchmark. It has no geographic claim.

## Configured development experiment

Run `uv run parkseg train --config configs/experiments/segformer-b0-rgb.json` for a multi-epoch SegFormer development experiment. The trainer creates a deterministic holdout from the locally acquired source training split, groups exact RGB duplicates into one partition, uses spatial flips on training images, selects a checkpoint by validation loss, and writes a checkpoint plus JSON run record. Reports include row indices, dataset revision when known, Git revision and working-tree fingerprint, package versions, device and configuration. This is neither reproduction of the official train/test split nor city-held-out evaluation, and the API excludes these runs from benchmark results.

For Track A, acquire complete original splits and run `uv run parkseg data download --split train --all` and `uv run parkseg data download --split test --all`, then use `uv run parkseg train --official-split --config configs/experiments/segformer-b0-rgb.json`. This fixed-epoch protocol trains on all source training rows and evaluates the source test rows once after training; it does not tune or select checkpoints on test metrics. It fails closed if the acquisition revisions differ or exact RGB imagery crosses the split boundary. Bounded acquisitions can exercise the path but remain ineligible for benchmark summaries. Track A is explicitly non-geographic.

Choose an RGB+NIR model ID in the JSON config to train a four-channel model. Both model variants require the source sample to contain NIR. The development trainer supports cross-entropy, BCE, Dice, focal, Tversky and combined BCE/Dice losses, plus an option to freeze the encoder. Learning-rate schedules, mixed precision, gradient accumulation/clipping, early stopping, MLflow integration, resume support and geographic dataset grouping are not available. City-held-out evaluation remains blocked pending verified city evidence and independent labels. The hosted UTEL checkpoint remains catalogued but is not loaded by this trainer.
