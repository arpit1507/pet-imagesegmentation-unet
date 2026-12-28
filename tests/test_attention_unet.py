"""CPU unit checks for the optional attention model (no dataset download needed)."""
import torch
import pytest

from pet_imagesegmentation_unet.models.attention_unet import AttentionUNet
from pet_imagesegmentation_unet.training.losses import CombinedLoss


@pytest.mark.parametrize("height,width", [(64, 64), (65, 77), (128, 128)])
def test_forward_shapes_and_logits(height, width):
    model = AttentionUNet(base_channels=4)
    model.eval()
    with torch.no_grad():
        y = model(torch.randn(1, 3, height, width))
    assert y.shape == (1, 1, height, width)
    assert torch.isfinite(y).all()


def test_training_backward():
    model = AttentionUNet(base_channels=4)
    model.train()
    x = torch.randn(2, 3, 64, 64)
    targets = torch.randint(0, 2, (2, 1, 64, 64)).float()
    loss = CombinedLoss()(model(x), targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.output.weight.grad is not None
    assert torch.isfinite(model.output.weight.grad).all()
