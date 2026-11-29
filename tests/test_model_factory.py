import torch

from parkseg.models.registry import build_segformer, parameter_counts


def test_four_channel_segformer_forward_backward() -> None:
    model = build_segformer("segformer-b0-rgbnir", nir_init="mean")
    x = torch.rand(1, 4, 64, 64)
    logits = model(pixel_values=x).logits
    assert logits.shape[:2] == (1, 2)
    logits.mean().backward()
    assert model.segformer.stages[0].patch_embeddings.proj.weight.grad is not None


def test_nir_zero_initialization() -> None:
    model = build_segformer("segformer-b0-rgbnir", nir_init="zero")
    stem = model.segformer.stages[0].patch_embeddings.proj
    assert torch.count_nonzero(stem.weight[:, 3]).item() == 0


def test_encoder_freeze_preserves_trainable_decoder() -> None:
    model = build_segformer("segformer-b0-rgb", freeze_encoder=True)
    counts = parameter_counts(model)
    assert counts["trainable_parameters"] > 0
    assert counts["frozen_parameters"] > 0
    assert all(not parameter.requires_grad for parameter in model.segformer.parameters())
