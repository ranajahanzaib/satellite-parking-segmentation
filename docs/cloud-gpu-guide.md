# Linux GPU guide

The training runner selects CUDA when PyTorch reports it available. Before training, install a PyTorch build compatible with the host driver and CUDA runtime using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The lockfile and CI cover the project dependency set; CUDA-specific wheels, multi-GPU training and distributed execution have not been validated.
