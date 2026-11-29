# RGB and NIR

The current dataset viewer presents `rgb`, `nir` and `mask` as 512 × 512 images. The local manifest checks decoded dimensions and computes pixel checksums. In the installed model registry, B0 RGB and RGB+NIR constructors are available. Four-channel weights preserve the RGB stem and initialize the extra NIR plane by one of three explicit strategies: mean of RGB kernels, zero, or PyTorch's random convolution initialization.

The smoke trainer uses RGB only. Training-only normalization statistics, controlled paired RGB/RGB+NIR experiments, spectral augmentations, and acquisition alignment checks beyond dimension equality are unavailable. Equal dimensions do not prove pixel-perfect registration.
