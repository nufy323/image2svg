"""轻量多头 U-Net：交点热图、拓扑类型、重墨区域。"""

from __future__ import annotations

import torch
from torch import nn

from experiments.junction_unet.config import (
    HEATMAP_PRIOR_BIAS,
    N_TYPE_CLASSES,
    UNET_BASE_CHANNELS,
    UNET_DEPTH,
    UNET_GROUP_NORM_GROUPS,
)


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(UNET_GROUP_NORM_GROUPS, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class JunctionUNet(nn.Module):
    """单通道灰度输入，四个 encoder/decoder 层，三个输出头。"""

    def __init__(
        self,
        *,
        in_channels: int = 1,
        base_channels: int = UNET_BASE_CHANNELS,
        depth: int = UNET_DEPTH,
        n_type_classes: int = N_TYPE_CLASSES,
        include_overlap_head: bool = True,
    ) -> None:
        super().__init__()
        assert depth >= 2, f"depth 至少为 2，收到 {depth}"
        assert base_channels >= 4, f"base_channels 太小: {base_channels}"
        self.include_overlap_head = include_overlap_head
        channels = [base_channels * (2**level) for level in range(depth)]
        self.encoder = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = in_channels
        for width in channels:
            self.encoder.append(ConvBlock(prev, width))
            self.pools.append(nn.MaxPool2d(2))
            prev = width
        self.bottleneck = ConvBlock(channels[-1], channels[-1] * 2)
        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        prev = channels[-1] * 2
        for width in reversed(channels):
            self.up.append(nn.ConvTranspose2d(prev, width, kernel_size=2, stride=2))
            self.decoder.append(ConvBlock(prev, width))
            prev = width
        self.heatmap_head = nn.Conv2d(channels[0], 1, kernel_size=1)
        nn.init.constant_(self.heatmap_head.bias, HEATMAP_PRIOR_BIAS)
        self.type_head = nn.Conv2d(channels[0], n_type_classes, kernel_size=1)
        self.overlap_head = nn.Conv2d(channels[0], 1, kernel_size=1) if include_overlap_head else None

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        assert image.ndim == 4 and image.shape[1] == 1, f"输入应为 (N,1,H,W)，收到 {tuple(image.shape)}"
        skips: list[torch.Tensor] = []
        hidden = image
        for block, pool in zip(self.encoder, self.pools):
            hidden = block(hidden)
            skips.append(hidden)
            hidden = pool(hidden)
        hidden = self.bottleneck(hidden)
        for upsample, block, skip in zip(self.up, self.decoder, reversed(skips)):
            hidden = upsample(hidden)
            if hidden.shape[-2:] != skip.shape[-2:]:
                hidden = nn.functional.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = torch.cat([skip, hidden], dim=1)
            hidden = block(hidden)
        outputs = {
            "heatmap": torch.sigmoid(self.heatmap_head(hidden)),
            "type_logits": self.type_head(hidden),
        }
        if self.overlap_head is not None:
            outputs["overlap"] = torch.sigmoid(self.overlap_head(hidden))
        return outputs
