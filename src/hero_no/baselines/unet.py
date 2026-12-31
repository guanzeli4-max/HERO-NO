"""B3: U-Net baseline (W9, docx Table 6).

Canonical Ronneberger-Fischer-Brox 2015 U-Net adapted for regression
output. 4-level encoder/decoder (sufficient for the docx 128×128 grid:
128 → 64 → 32 → 16 → 8 bottleneck), 2 conv layers per block with
BatchNorm + ReLU, MaxPool down, transposed-conv up, concatenated skip
connections.

Architecture follows the reference PyTorch implementation at
github.com/jvanvugt/pytorch-unet (no center-crop because we use
`padding=1` so spatial dims survive).

References:
  [1]    Ronneberger, Fischer, Brox 2015, U-Net: Convolutional Networks
         for Biomedical Image Segmentation
  [docx] Table 6 (B3 row)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from hero_no.baselines._base import BaselineModule


def _double_conv(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two consecutive 3x3 conv + BatchNorm + ReLU layers."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class _Down(nn.Module):
    """MaxPool 2x then double conv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = _double_conv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class _Up(nn.Module):
    """Transposed conv up 2x, concat skip, double conv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        # In-channels here counts the skip path too (in_ch already includes it).
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = _double_conv(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if necessary so x matches skip's spatial size (handles odd dims).
        dy = skip.size(-2) - x.size(-2)
        dx = skip.size(-1) - x.size(-1)
        if dx or dy:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetBaseline(BaselineModule):
    """4-level U-Net: 7-channel input -> 3-channel output.

    Default `base_channels=32` gives ~1.9 M parameters at 128×128 — a fair
    apples-to-apples comparison with FNO modes 16 (~2.4 M). Doubling
    base_channels quadruples params.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels

        # Encoder
        self.in_conv = _double_conv(self.INPUT_CHANNELS, c)         # 7 -> c
        self.down1 = _Down(c,     c * 2)                            # c -> 2c
        self.down2 = _Down(c * 2, c * 4)                            # 2c -> 4c
        self.down3 = _Down(c * 4, c * 8)                            # 4c -> 8c
        self.bottleneck = _Down(c * 8, c * 16)                      # 8c -> 16c

        # Decoder
        self.up1 = _Up(c * 16, c * 8)                               # 16c+8c -> 8c
        self.up2 = _Up(c * 8,  c * 4)                               # 8c+4c -> 4c
        self.up3 = _Up(c * 4,  c * 2)                               # 4c+2c -> 2c
        self.up4 = _Up(c * 2,  c)                                   # 2c+c  -> c

        self.out_conv = nn.Conv2d(c, self.OUTPUT_CHANNELS, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.in_conv(x)             # (B, c, H, W)
        s1 = self.down1(s0)              # (B, 2c, H/2, W/2)
        s2 = self.down2(s1)              # (B, 4c, H/4, W/4)
        s3 = self.down3(s2)              # (B, 8c, H/8, W/8)
        b  = self.bottleneck(s3)         # (B, 16c, H/16, W/16)

        x = self.up1(b,  s3)             # (B, 8c, H/8, W/8)
        x = self.up2(x,  s2)             # (B, 4c, H/4, W/4)
        x = self.up3(x,  s1)             # (B, 2c, H/2, W/2)
        x = self.up4(x,  s0)             # (B, c, H, W)
        return self.out_conv(x)          # (B, 3, H, W)
