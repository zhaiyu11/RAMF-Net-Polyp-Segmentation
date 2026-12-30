"""Four original / official classic medical & semantic segmentation architectures.

No encoder substitution is applied — each model preserves its canonical paper architecture:
  1. unet        : Original U-Net (Ronneberger et al., MICCAI 2015)
                   5-stage pure-CNN encoder-decoder [64, 128, 256, 512, 1024]
  2. att_unet    : Original Attention U-Net (Oktay et al., MIDL 2018)
                   5-stage pure-CNN encoder [64, 128, 256, 512, 1024] + 4 additive Attention Gates
  3. unetpp      : Original UNet++ / NestedUNet (Zhou et al., DLMIA 2018 / TMI 2019)
                   5-stage pure-CNN nested dense skips [32, 64, 128, 256, 512] + 4-level deep supervision
  4. deeplabv3p  : Original DeepLabV3+ (Chen et al., ECCV 2018)
                   Official dilated ResNet-50 (output stride 16) + ASPP (6, 12, 18) + stride-4 decoder
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_EXTRA_DEPS = os.environ.get("RAMF_EXTRA_DEPS", "")
if _EXTRA_DEPS and Path(_EXTRA_DEPS).exists() and _EXTRA_DEPS not in sys.path:
    sys.path.insert(0, _EXTRA_DEPS)
import torchvision.models as tv_models

BASELINE_MODELS = ("unet", "att_unet", "unetpp", "deeplabv3p")


class ConvBlock(nn.Module):
    """Standard double 3x3 Conv-BN-ReLU block used in official U-Net / AttUNet / UNet++."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class OriginalUNet(nn.Module):
    """Original U-Net (Ronneberger et al., MICCAI 2015), channels [64, 128, 256, 512, 1024]."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.bottleneck = ConvBlock(512, 1024)

        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    @staticmethod
    def _match_and_cat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([up, skip], dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(self._match_and_cat(self.up4(b), e4))
        d3 = self.dec3(self._match_and_cat(self.up3(d4), e3))
        d2 = self.dec2(self._match_and_cat(self.up2(d3), e2))
        d1 = self.dec1(self._match_and_cat(self.up1(d2), e1))
        return (self.head(d1),)


class AttentionGate(nn.Module):
    """Original additive Attention Gate (Oktay et al., Attention U-Net, MIDL 2018)."""

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(g1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        psi = self.psi(self.relu(g1 + x1))
        return x * psi


class OriginalAttentionUNet(nn.Module):
    """Original Attention U-Net (Oktay et al., MIDL 2018), channels [64, 128, 256, 512, 1024]."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.bottleneck = ConvBlock(512, 1024)

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(1024, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.ag4 = AttentionGate(f_g=512, f_l=512, f_int=256)
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.ag3 = AttentionGate(f_g=256, f_l=256, f_int=128)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.ag2 = AttentionGate(f_g=128, f_l=128, f_int=64)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.ag1 = AttentionGate(f_g=64, f_l=64, f_int=32)
        self.dec1 = ConvBlock(128, 64)

        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([self.ag4(d4, e4), d4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([self.ag3(d3, e3), d3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([self.ag2(d2, e2), d2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([self.ag1(d1, e1), d1], dim=1))
        return (self.head(d1),)


class OriginalUNetPP(nn.Module):
    """Original UNet++ / NestedUNet (Zhou et al., DLMIA 2018 / TMI 2019).

    Standard paper channel widths [32, 64, 128, 256, 512] with full nested dense
    skip pathways and 4-level deep supervision.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super().__init__()
        nb = (32, 64, 128, 256, 512)
        self.pool = nn.MaxPool2d(2, 2)

        self.conv0_0 = ConvBlock(in_channels, nb[0])
        self.conv1_0 = ConvBlock(nb[0], nb[1])
        self.conv2_0 = ConvBlock(nb[1], nb[2])
        self.conv3_0 = ConvBlock(nb[2], nb[3])
        self.conv4_0 = ConvBlock(nb[3], nb[4])

        self.conv0_1 = ConvBlock(nb[0] + nb[1], nb[0])
        self.conv1_1 = ConvBlock(nb[1] + nb[2], nb[1])
        self.conv2_1 = ConvBlock(nb[2] + nb[3], nb[2])
        self.conv3_1 = ConvBlock(nb[3] + nb[4], nb[3])

        self.conv0_2 = ConvBlock(nb[0] * 2 + nb[1], nb[0])
        self.conv1_2 = ConvBlock(nb[1] * 2 + nb[2], nb[1])
        self.conv2_2 = ConvBlock(nb[2] * 2 + nb[3], nb[2])

        self.conv0_3 = ConvBlock(nb[0] * 3 + nb[1], nb[0])
        self.conv1_3 = ConvBlock(nb[1] * 3 + nb[2], nb[1])

        self.conv0_4 = ConvBlock(nb[0] * 4 + nb[1], nb[0])

        self.final1 = nn.Conv2d(nb[0], num_classes, kernel_size=1)
        self.final2 = nn.Conv2d(nb[0], num_classes, kernel_size=1)
        self.final3 = nn.Conv2d(nb[0], num_classes, kernel_size=1)
        self.final4 = nn.Conv2d(nb[0], num_classes, kernel_size=1)

    @staticmethod
    def _up(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self._up(x4_0, x3_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self._up(x3_1, x2_0)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self._up(x2_2, x1_0)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self._up(x1_3, x0_0)], dim=1))

        # Primary output first (L4 full-depth nested output)
        return self.final4(x0_4), self.final3(x0_3), self.final2(x0_2), self.final1(x0_1)


class ASPP(nn.Module):
    """Official DeepLabV3+ Atrous Spatial Pyramid Pooling (rates 6, 12, 18 for OS=16)."""

    def __init__(self, in_ch: int, out_ch: int = 256, rates: Tuple[int, int, int] = (6, 12, 18)):
        super().__init__()
        self.b0 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (2 + len(rates)), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sz = x.shape[-2:]
        feats = [self.b0(x)] + [b(x) for b in self.branches]
        feats.append(F.interpolate(self.pool(x), size=sz, mode="bilinear", align_corners=False))
        return self.project(torch.cat(feats, dim=1))


class OriginalDeepLabV3Plus(nn.Module):
    """Original DeepLabV3+ (Chen et al., ECCV 2018) with official dilated ResNet-50 (OS=16).

    Uses torchvision's ResNet-50 with `replace_stride_with_dilation=[False, False, True]`
    (output stride 16), ASPP with rates (6, 12, 18), and stride-4 48-channel low-level fusion.
    """

    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = tv_models.resnet50(
            weights=weights,
            replace_stride_with_dilation=[False, False, True],
        )
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1  # stride 4, 256 ch
        self.layer2 = net.layer2  # stride 8, 512 ch
        self.layer3 = net.layer3  # stride 16, 1024 ch
        self.layer4 = net.layer4  # stride 16 (dilated), 2048 ch

        self.aspp = ASPP(2048, 256, rates=(6, 12, 18))
        self.low_proj = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor]:
        in_size = x.shape[-2:]
        s = self.stem(x)
        low_feat = self.layer1(s)
        high_feat = self.layer4(self.layer3(self.layer2(low_feat)))

        high = self.aspp(high_feat)
        low = self.low_proj(low_feat)
        high_up = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        out = self.decoder(torch.cat([high_up, low], dim=1))
        out = F.interpolate(out, size=in_size, mode="bilinear", align_corners=False)
        return (out,)


def build_baseline(name: str, pretrained: bool = True) -> nn.Module:
    if name == "unet":
        return OriginalUNet()
    if name == "att_unet":
        return OriginalAttentionUNet()
    if name == "unetpp":
        return OriginalUNetPP()
    if name == "deeplabv3p":
        return OriginalDeepLabV3Plus(pretrained=pretrained)
    raise ValueError(f"Unknown baseline {name!r}; expected one of {BASELINE_MODELS}")
