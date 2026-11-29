import pytest
import torch

from parkseg.losses.segmentation import SUPPORTED_LOSSES, segmentation_loss


@pytest.mark.parametrize("loss_name", SUPPORTED_LOSSES)
def test_supported_losses_produce_gradients(loss_name: str) -> None:
    logits = torch.randn(2, 2, 8, 8, requires_grad=True)
    target = torch.randint(0, 2, (2, 8, 8))
    loss = segmentation_loss(logits, target, name=loss_name)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_loss_rejects_nonbinary_targets() -> None:
    with pytest.raises(ValueError, match="only binary"):
        segmentation_loss(torch.zeros(1, 2, 2, 2), torch.full((1, 2, 2), 0.5))
