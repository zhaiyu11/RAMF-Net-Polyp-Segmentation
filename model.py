"""Scheme A: Residual Adaptive Multi-Scale Feature Fusion Network (RAMF-Net).

Built on a shared ImageNet-pretrained PVTv2-B2 encoder (4 pyramid levels,
strides 4/8/16/32) with controlled ablation variants:
  - baseline     : PVTv2-B2 + 4-stage top-down FPN decoder
  - uniform_msf  : + 4-scale fixed uniform (1/4) cross-level feature fusion
  - naive_asff   : + 4-scale unconstrained per-pixel Softmax ASFF
  - ramf_rscaf   : + Residual Scale-Channel Adaptive Fusion (RSCAF) only
  - ramf_full    : + RSCAF + Uncertainty-Guided Frequency-Aware Spatial Fusion (UGFSF)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local cached timm & HF weights can be loaded offline when present
_EXTRA_DEPS = os.environ.get("RAMF_EXTRA_DEPS", "")
if _EXTRA_DEPS and Path(_EXTRA_DEPS).exists() and _EXTRA_DEPS not in sys.path:
    sys.path.insert(0, _EXTRA_DEPS)
import timm

VARIANTS = ("baseline", "uniform_msf", "naive_asff", "ramf_rscaf", "ramf_full")


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, groups: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DWSepConv(nn.Module):
    """Lightweight depthwise-separable conv block used for cross-scale alignment."""

    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RefineBlock(nn.Module):
    """Residual refinement block shared identically across all variants."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = ConvBNReLU(ch, ch, 3)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        return self.act(h + self.conv2(h))


class MultiScaleFusionHead(nn.Module):
    """Cross-level 4-scale fusion head supporting uniform, naive_asff, and RSCAF.

    - uniform_msf: fixed equal 1/4 weights across aligned scales.
    - naive_asff : unconstrained per-pixel 4-way spatial softmax (ASFF style).
    - rscaf      : Residual Scale-Channel Adaptive Fusion:
                   alpha_k = (1 - gamma) * (1/4) + gamma * softmax_k(s)
                   where s is predicted from global avg+max pooled multi-scale
                   descriptors with zero-initialized output layer so the module
                   starts strictly at uniform fusion with maximal router gradient.
    """

    def __init__(self, ch: int, mode: str, num_scales: int = 4):
        super().__init__()
        assert mode in ("uniform_msf", "naive_asff", "rscaf")
        self.ch = ch
        self.mode = mode
        self.num_scales = num_scales

        self.align = nn.ModuleList([DWSepConv(ch) for _ in range(num_scales)])
        self.out_conv = ConvBNReLU(ch, ch, 3)

        if mode == "naive_asff":
            self.compress = nn.ModuleList([ConvBNReLU(ch, 8, 1) for _ in range(num_scales)])
            self.score = nn.Conv2d(8 * num_scales, num_scales, 1)
        elif mode == "rscaf":
            hidden = max(ch // 2, 32)
            # Global avg + max pooled descriptor across all 4 scales: (B, 2*K*C) -> (B, K*C)
            self.router = nn.Sequential(
                nn.Linear(2 * num_scales * ch, hidden, bias=False),
                nn.LayerNorm(hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, num_scales * ch, bias=True),
            )
            # Zero-init final router layer => exact 1/4 uniform weights at step 0
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
            # Learnable residual blending strength gamma = sigmoid(gamma_logit) in (0, 1)
            self.gamma_logit = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        feats: List[torch.Tensor],
        target_size: Tuple[int, int],
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        aligned = [
            layer(
                x if x.shape[-2:] == target_size
                else F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            )
            for layer, x in zip(self.align, feats)
        ]
        stacked = torch.stack(aligned, dim=1)  # (B, K, C, H, W)
        diag = None

        if self.mode == "uniform_msf":
            fused = stacked.mean(dim=1)
        elif self.mode == "naive_asff":
            comp = torch.cat([c(a) for c, a in zip(self.compress, aligned)], dim=1)
            w = self.score(comp).softmax(dim=1)  # (B, K, H, W)
            fused = (stacked * w.unsqueeze(2)).sum(dim=1)
            if return_diag:
                diag = {"scale_weights": w.mean(dim=(2, 3))}  # (B, K)
        else:  # rscaf
            b, k, c, _, _ = stacked.shape
            avg_p = stacked.mean(dim=(3, 4))  # (B, K, C)
            max_p = stacked.amax(dim=(3, 4))  # (B, K, C)
            desc = torch.cat([avg_p, max_p], dim=-1).reshape(b, 2 * k * c)
            logits = self.router(desc).view(b, k, c)
            w_adapt = logits.softmax(dim=1)  # (B, K, C), sums to 1 across scales
            gamma = torch.sigmoid(self.gamma_logit)
            w_eff = (1.0 - gamma) * (1.0 / k) + gamma * w_adapt
            fused = (stacked * w_eff.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
            if return_diag:
                diag = {
                    "gamma": gamma.detach(),
                    "scale_weights": w_eff.mean(dim=2).detach(),  # (B, K)
                }

        return self.out_conv(fused), diag


class UncertaintyFreqGate(nn.Module):
    """Uncertainty-Guided Frequency-Aware Spatial Fusion (UGFSF).

    Decomposes features into low-frequency semantics (3x3 AvgPool) and
    high-frequency boundary residual (x - AvgPool(x)), then gates high-freq
    detail using prediction uncertainty U = 1 - 2|P - 0.5| and low-freq
    semantics using foreground/background probability P, applied via a
    zero-initialized residual projection for stable optimization.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.high_gate = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.low_gate = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.high_proj = ConvBNReLU(ch, ch, 3)
        self.low_proj = ConvBNReLU(ch, ch, 3)
        self.fuse_out = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        # Near-zero init final BN gamma => near-identity at step 0 with immediate grad flow
        nn.init.constant_(self.fuse_out[1].weight, 0.01)
        nn.init.zeros_(self.fuse_out[1].bias)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, coarse_logits: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(
            F.interpolate(coarse_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        )
        # Detach coarse probability? Keeping gradient allows deep head alignment,
        # while uncertainty U focuses high-frequency injection on ambiguous contours.
        uncertainty = 1.0 - 2.0 * torch.abs(prob - 0.5)

        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - low

        high_abs = high.abs()
        high_in = torch.cat(
            [uncertainty, high_abs.mean(dim=1, keepdim=True), high_abs.amax(dim=1, keepdim=True)],
            dim=1,
        )
        g_high = self.high_gate(high_in) * (0.5 + 0.5 * uncertainty)

        low_in = torch.cat([prob, 1.0 - prob, low.mean(dim=1, keepdim=True)], dim=1)
        g_low = self.low_gate(low_in)

        delta = self.high_proj(high) * g_high + self.low_proj(low) * g_low
        return self.act(x + self.fuse_out(delta))


class RAMFPolypNet(nn.Module):
    """PVTv2-B2 Polyp Segmentation Network with configurable fusion variant."""

    def __init__(
        self,
        variant: str = "ramf_full",
        channels: int = 64,
        pretrained: bool = True,
        backbone_name: str = "pvt_v2_b2.in1k",
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        self.variant = variant
        self.channels = channels
        self.backbone_name = backbone_name

        # Shared layers initialized FIRST so every variant shares identical initial weights
        # for encoder, projections, top-down decoders, and prediction heads given a fixed seed.
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        enc_channels = list(self.backbone.feature_info.channels())  # [64, 128, 320, 512]
        assert len(enc_channels) == 4, f"Expected 4 stages, got {enc_channels}"

        self.proj = nn.ModuleList([ConvBNReLU(c, channels, 1) for c in enc_channels])
        self.dec4 = RefineBlock(channels)
        self.dec3 = RefineBlock(channels)
        self.dec2 = RefineBlock(channels)
        self.dec1 = RefineBlock(channels)

        self.head4 = nn.Conv2d(channels, 1, 1)
        self.head3 = nn.Conv2d(channels, 1, 1)
        self.head2 = nn.Conv2d(channels, 1, 1)
        self.head1 = nn.Conv2d(channels, 1, 1)

        # Variant-specific modules initialized inside isolated RNG snapshot so they
        # do not disturb downstream training RNG stream.
        rng_state = torch.get_rng_state()
        self.fusion_heads: Optional[nn.ModuleList] = None
        if variant in ("uniform_msf", "naive_asff", "ramf_rscaf", "ramf_full"):
            fusion_mode = "rscaf" if variant in ("ramf_rscaf", "ramf_full") else variant
            self.fusion_heads = nn.ModuleList(
                [MultiScaleFusionHead(channels, mode=fusion_mode, num_scales=4) for _ in range(4)]
            )

        self.ugfsf: Optional[nn.ModuleList] = None
        if variant == "ramf_full":
            # Applied at decoding stages 3, 2, 1 (index 0->stage3, 1->stage2, 2->stage1)
            self.ugfsf = nn.ModuleList([UncertaintyFreqGate(channels) for _ in range(3)])
        torch.set_rng_state(rng_state)

    def forward(
        self, x: torch.Tensor, return_diag: bool = False
    ):
        input_size = x.shape[-2:]
        e1, e2, e3, e4 = self.backbone(x)
        f = [p(e) for p, e in zip(self.proj, (e1, e2, e3, e4))]

        diags: Dict[str, Dict[str, torch.Tensor]] = {}
        if self.fusion_heads is not None:
            fused_feats = []
            for idx, head in enumerate(self.fusion_heads):
                m_i, d_i = head(f, f[idx].shape[-2:], return_diag=return_diag)
                fused_feats.append(m_i)
                if return_diag and d_i is not None:
                    diags[f"stage{idx + 1}"] = d_i
            m1, m2, m3, m4 = fused_feats
        else:
            m1, m2, m3, m4 = f

        d4 = self.dec4(m4)
        o4 = self.head4(d4)

        m3_in = self.ugfsf[0](m3, o4) if self.ugfsf is not None else m3
        d3 = self.dec3(m3_in + F.interpolate(d4, size=m3.shape[-2:], mode="bilinear", align_corners=False))
        o3 = self.head3(d3)

        m2_in = self.ugfsf[1](m2, o3) if self.ugfsf is not None else m2
        d2 = self.dec2(m2_in + F.interpolate(d3, size=m2.shape[-2:], mode="bilinear", align_corners=False))
        o2 = self.head2(d2)

        m1_in = self.ugfsf[2](m1, o2) if self.ugfsf is not None else m1
        d1 = self.dec1(m1_in + F.interpolate(d2, size=m1.shape[-2:], mode="bilinear", align_corners=False))
        o1 = self.head1(d1)

        outs = tuple(
            F.interpolate(o, size=input_size, mode="bilinear", align_corners=False)
            for o in (o1, o2, o3, o4)
        )
        if return_diag:
            return outs, diags
        return outs


def structure_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Weighted BCE + weighted IoU structure loss (PraNet / Polyp-PVT / EMCAD standard)."""
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3)).clamp_min(1e-6)

    prob = torch.sigmoid(logits)
    inter = ((prob * mask) * weit).sum(dim=(2, 3))
    union = ((prob + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


def deep_supervision_loss(
    outputs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    weights: Tuple[float, float, float, float] = (1.0, 0.5, 0.25, 0.25),
) -> torch.Tensor:
    total = outputs[0].new_zeros(())
    for w, o in zip(weights, outputs):
        total = total + w * structure_loss(o, mask)
    return total
