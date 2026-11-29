# Apple Silicon notes

The training runner selects Apple Metal Performance Shaders (MPS) when PyTorch reports it available, otherwise CUDA or CPU. The smoke command downsizes images to a configurable size (64 by default) and performs one optimizer update. It checks that the training pipeline can run; it is not a throughput or memory benchmark. Multi-epoch Apple Silicon performance has not been characterized.
