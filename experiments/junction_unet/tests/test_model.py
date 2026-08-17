"""模型形状、损失有限、反向传播、CPU 过拟合；有 MPS 时再跑一次前向。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from experiments.junction_unet.config import HEATMAP_PRIOR_BIAS
from experiments.junction_unet.losses import junction_losses
from experiments.junction_unet.model import JunctionUNet
from experiments.junction_unet.train import load_checkpoint, resolve_device, save_checkpoint, set_seed


def _tiny_model() -> JunctionUNet:
    return JunctionUNet(base_channels=8, depth=2)


def test_no_overlap_head_omits_mask() -> None:
    model = JunctionUNet(base_channels=8, depth=2, include_overlap_head=False)
    outputs = model(torch.rand(1, 1, 32, 32))
    assert "overlap" not in outputs
    assert outputs["heatmap"].shape == (1, 1, 32, 32)


def test_heatmap_head_bias_is_low_prior() -> None:
    model = _tiny_model()
    assert model.heatmap_head.bias is not None
    assert abs(float(model.heatmap_head.bias.detach()) - HEATMAP_PRIOR_BIAS) < 1e-5


def test_loss_finite_and_backward() -> None:
    model = _tiny_model()
    image = torch.rand(2, 1, 32, 32)
    outputs = model(image)
    batch = {
        "heatmap": torch.rand(2, 32, 32),
        "type_index": torch.zeros(2, 32, 32, dtype=torch.long),
        "type_weight": torch.ones(2, 32, 32),
        "overlap": torch.rand(2, 32, 32),
    }
    losses = junction_losses(outputs, batch)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    assert grads, "反向传播后应有梯度"


def test_single_batch_overfit() -> None:
    set_seed(0)
    model = _tiny_model()
    image = torch.rand(1, 1, 32, 32)
    heatmap = torch.zeros(1, 32, 32)
    heatmap[0, 16, 16] = 1.0
    type_index = torch.full((1, 32, 32), 255, dtype=torch.long)
    type_index[0, 15:18, 15:18] = 0
    type_weight = torch.zeros(1, 32, 32)
    type_weight[0, 15:18, 15:18] = 1.0
    overlap = torch.zeros(1, 32, 32)
    overlap[0, 14:19, 14:19] = 1.0
    batch = {
        "heatmap": heatmap,
        "type_index": type_index,
        "type_weight": type_weight,
        "overlap": overlap,
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses: list[float] = []
    for _ in range(25):
        optimizer.zero_grad()
        outputs = model(image)
        total = junction_losses(outputs, batch)["total"]
        total.backward()
        optimizer.step()
        losses.append(float(total.detach()))
    assert losses[-1] < losses[0] * 0.7, losses


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = _tiny_model()
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"model_state": model.state_dict(), "epoch": 3})
    payload = load_checkpoint(path, "cpu")
    restored = _tiny_model()
    restored.load_state_dict(payload["model_state"])
    assert payload["epoch"] == 3
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        left = model(x)["heatmap"]
        right = restored(x)["heatmap"]
    assert torch.allclose(left, right)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="本机无 MPS")
def test_mps_forward_smoke() -> None:
    device = resolve_device("mps")
    assert device.type == "mps"
    model = _tiny_model().to(device)
    outputs = model(torch.rand(1, 1, 32, 32, device=device))
    assert outputs["heatmap"].device.type == "mps"
    assert torch.isfinite(outputs["heatmap"]).all()
