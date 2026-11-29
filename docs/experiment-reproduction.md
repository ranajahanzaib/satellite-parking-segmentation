# Experiment reproduction

The smoke report includes dataset source, source split, sample positions, one optimizer step, input size, seed, device, train and validation losses, validation metrics and checkpoint path. The multi-epoch development trainer additionally records config, source-row indices, exact duplicate groups, content-derived dataset fingerprint, selected validation-loss checkpoint, dependency versions and Git revision plus dirty-tree fingerprint. Both reports are ignored by Git; copy or archive them with their checkpoint when sharing an experiment.

MLflow logging, confidence intervals, cross-run reports and hardware detail beyond the selected device remain unavailable. Smoke and development runs are excluded from benchmark summaries. The development holdout is not official-split reproduction or geographic evaluation.
