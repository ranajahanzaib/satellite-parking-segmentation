"""Model registry metadata; constructors are loaded lazily by the training extra."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    channels: int | None
    role: str
    optional: bool = False
    availability: str = "constructor_available"


REGISTRY = (
    ModelSpec("background", "Background only", "baseline", 3, "sanity baseline"),
    ModelSpec("segformer-b0-rgb", "SegFormer B0 · RGB", "segformer", 3, "lightweight baseline"),
    ModelSpec("segformer-b0-rgbnir", "SegFormer B0 · RGB + NIR", "segformer", 4, "multispectral baseline"),
    ModelSpec("segformer-b1-rgb", "SegFormer B1 · RGB", "segformer", 3, "intermediate comparison"),
    ModelSpec("segformer-b2-rgb", "SegFormer B2 · RGB", "segformer", 3, "primary model"),
    ModelSpec("segformer-b2-rgbnir", "SegFormer B2 · RGB + NIR", "segformer", 4, "primary multispectral model"),
    ModelSpec("utel-segformer-large", "UTEL SegFormer Large", "external", None, "published reference; loader metadata unavailable", True, "metadata_only"),
    ModelSpec("deeplabv3plus", "DeepLabV3+", "deeplab", 3, "architecture comparison", True),
    ModelSpec("unet", "U-Net", "unet", 3, "architecture comparison", True),
)


def list_models() -> list[dict[str, object]]:
    return [asdict(model) for model in REGISTRY]


def build_segformer(model_id: str, *, pretrained: bool = False, nir_init: str = "mean", freeze_encoder: bool = False):
    """Construct a binary SegFormer; optional pretrained encoder uses HF weights.

    For RGB+NIR, the fourth stem channel is initialized by the documented
    ``mean``, ``zero`` or ``random`` strategy. RGB stem weights are preserved.
    """
    import torch
    from torch import nn
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    spec = next((item for item in REGISTRY if item.id == model_id), None)
    if spec is None or spec.family != "segformer":
        raise ValueError(f"Unsupported trainable model: {model_id}")
    if nir_init not in {"mean", "zero", "random"}:
        raise ValueError("nir_init must be mean, zero, or random")
    variant = model_id.split("-")[1]
    if pretrained:
        model_name = f"nvidia/segformer-{variant}-finetuned-ade-512-512"
        model = SegformerForSemanticSegmentation.from_pretrained(model_name, num_labels=2, ignore_mismatched_sizes=True)
    else:
        variant_config = {
            "b0": {"depths": [2, 2, 2, 2], "hidden_sizes": [32, 64, 160, 256]},
            "b1": {"depths": [2, 2, 2, 2], "hidden_sizes": [64, 128, 320, 512]},
            "b2": {"depths": [3, 4, 6, 3], "hidden_sizes": [64, 128, 320, 512]},
        }[variant]
        config = SegformerConfig(num_labels=2, id2label={0: "background", 1: "parking"}, label2id={"background": 0, "parking": 1}, **variant_config)
        model = SegformerForSemanticSegmentation(config)
    if spec.channels == 4:
        model.config.num_channels = 4
        # Transformers 5 exposes the Mix Transformer as four encoder stages.
        stem = model.segformer.stages[0].patch_embeddings.proj
        expanded = nn.Conv2d(4, stem.out_channels, stem.kernel_size, stem.stride, stem.padding, bias=stem.bias is not None)
        with torch.no_grad():
            expanded.weight[:, :3].copy_(stem.weight[:, :3])
            if nir_init == "mean":
                expanded.weight[:, 3:4].copy_(stem.weight.mean(dim=1, keepdim=True))
            elif nir_init == "zero":
                expanded.weight[:, 3:4].zero_()
            # PyTorch's Conv2d constructor supplies Kaiming initialization for random.
            if stem.bias is not None:
                expanded.bias.copy_(stem.bias)
        model.segformer.stages[0].patch_embeddings.proj = expanded
    if freeze_encoder:
        for parameter in model.segformer.parameters():
            parameter.requires_grad_(False)
    return model


def parameter_counts(model) -> dict[str, int]:
    """Return total and trainable parameter counts for a constructed model."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable, "frozen_parameters": total - trainable}
