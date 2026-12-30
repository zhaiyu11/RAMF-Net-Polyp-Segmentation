# -*- coding: utf-8 -*-
"""Generate a publication-grade pure-English figure for Section 3.4.2:
fig9_web_system_arch_en.{png,pdf}
(a) B/S Bilingual System Functional Architecture (Single-GPU Dual-Port)
(b) End-to-End Real-Time GPU Inference & Clinical Visualization Workflow
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path(__file__).resolve().parent / "figures"

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "savefig.dpi": 300,
})


def box(ax, x, y, w, h, title, body="", fc="#f8fafc", ec="#334155", title_c="#0f172a",
        body_c="#334155", lw=1.2, title_fs=9.0, body_fs=7.6, radius=0.015):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_fs, color=body_c, linespacing=1.25, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.3, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.08})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ==================== Panel (a): Functional Architecture ====================
    ax1.text(0.50, 0.965, "(a) Bilingual B/S System Functional Architecture (Single-GPU Process)",
             ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f294a")

    # Layer 1: Presentation Layer
    ax1.add_patch(FancyBboxPatch((0.02, 0.72), 0.96, 0.20, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#eff6ff", ec="#2563eb", lw=1.3, zorder=1))
    ax1.text(0.04, 0.895, "1. Presentation Layer (Zero-CDN HTML5 / SVG Clients)",
             ha="left", va="center", fontsize=8.8, fontweight="bold", color="#1d4ed8", zorder=2)
    box(ax1, 0.045, 0.74, 0.28, 0.125, "Dual-Port Bilingual UI", "ZH (:8080) & Pure EN (:8081)\nSingle / Batch Drag-Drop Upload",
        fc="#ffffff", ec="#3b82f6", title_fs=8.4, body_fs=7.3)
    box(ax1, 0.360, 0.74, 0.28, 0.125, "4-View Clinical Renderer", "Orig | Overlay | Prob P1 | Unc. U\nLive Threshold (0.10–0.90)",
        fc="#ffffff", ec="#3b82f6", title_fs=8.4, body_fs=7.3)
    box(ax1, 0.675, 0.74, 0.28, 0.125, "Interpretability & Compare", "Live RSCAF E1–E4 Weights SVG\nSide-by-Side 5-Baseline View",
        fc="#ffffff", ec="#3b82f6", title_fs=8.4, body_fs=7.3)

    # Layer 2: RESTful API Layer
    ax1.add_patch(FancyBboxPatch((0.02, 0.50), 0.96, 0.16, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#ecfdf5", ec="#059669", lw=1.3, zorder=1))
    ax1.text(0.04, 0.635, "2. Service & RESTful API Layer (Python ThreadingHTTPServer)",
             ha="left", va="center", fontsize=8.8, fontweight="bold", color="#047857", zorder=2)
    box(ax1, 0.045, 0.52, 0.28, 0.092, "GET /api/info?lang=zh|en", "GPU Status, Warmup & Samples",
        fc="#ffffff", ec="#10b981", title_fs=8.2, body_fs=7.2)
    box(ax1, 0.360, 0.52, 0.28, 0.092, "POST /api/predict", "JSON Payload + Base64 I/O",
        fc="#ffffff", ec="#10b981", title_fs=8.2, body_fs=7.2)
    box(ax1, 0.675, 0.52, 0.28, 0.092, "Concurrency & Isolation", "INFER_LOCK + ZH/EN Logs",
        fc="#ffffff", ec="#10b981", title_fs=8.2, body_fs=7.2)

    # Layer 3: GPU Inference & Post-processing Layer
    ax1.add_patch(FancyBboxPatch((0.02, 0.24), 0.96, 0.20, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#fff7ed", ec="#ea580c", lw=1.3, zorder=1))
    ax1.text(0.04, 0.415, "3. GPU Inference & Quantitative Analysis Layer (Shared ModelManager)",
             ha="left", va="center", fontsize=8.8, fontweight="bold", color="#c2410c", zorder=2)
    box(ax1, 0.045, 0.26, 0.29, 0.125, "RAMF-Net FP16 Engine", "Pre-Loaded on RTX 3060 (352px)\n~45–52 ms/frame (19–22 FPS)",
        fc="#ffffff", ec="#f97316", title_fs=8.3, body_fs=7.3)
    box(ax1, 0.365, 0.26, 0.27, 0.125, "Lazy Baseline Loader", "U-Net / Att-UNet / UNet++\nDeepLabV3+ / Naive ASFF",
        fc="#ffffff", ec="#f97316", title_fs=8.3, body_fs=7.3)
    box(ax1, 0.665, 0.26, 0.29, 0.125, "Native-Res Analyzer", "Sigmoid + CC Denoise (>=10 px)\nArea %, Conf %, Dice/IoU/BF1",
        fc="#ffffff", ec="#f97316", title_fs=8.3, body_fs=7.3)

    # Layer 4: Offline Data & Storage Layer
    ax1.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.14, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#f8fafc", ec="#475569", lw=1.3, zorder=1))
    ax1.text(0.04, 0.155, "4. Offline Model, Cache & Export Layer (Intranet-Ready, HF_HUB_OFFLINE=1)",
             ha="left", va="center", fontsize=8.8, fontweight="bold", color="#334155", zorder=2)
    box(ax1, 0.045, 0.058, 0.28, 0.075, "Local Checkpoints", "best.pt (Seed 42 Weights)",
        fc="#ffffff", ec="#64748b", title_fs=8.1, body_fs=7.1)
    box(ax1, 0.360, 0.058, 0.28, 0.075, "Curated Demo Suite", "10 Cases Across 5 Benchmarks",
        fc="#ffffff", ec="#64748b", title_fs=8.1, body_fs=7.1)
    box(ax1, 0.675, 0.058, 0.28, 0.075, "Clinical Exports", "Overlay PNG / Mask / Batch CSV",
        fc="#ffffff", ec="#64748b", title_fs=8.1, body_fs=7.1)

    # Bidirectional vertical connectors between layers
    for x_mid in (0.185, 0.500, 0.815):
        arrow(ax1, x_mid, 0.72, x_mid, 0.662, color="#2563eb", lw=1.2)
        arrow(ax1, x_mid, 0.50, x_mid, 0.442, color="#059669", lw=1.2)
        arrow(ax1, x_mid, 0.24, x_mid, 0.182, color="#ea580c", lw=1.2)

    # ==================== Panel (b): End-to-End Inference Workflow ====================
    ax2.text(0.50, 0.965, "(b) End-to-End Real-Time Inference & Clinical Workflow",
             ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f294a")

    steps = [
        ("Step 1: Image Acquisition & Request",
         "User uploads PNG/JPG/BMP (Single or Batch) or selects built-in 5-benchmark case\n+ configures threshold tau in [0.10, 0.90] and optional comparison baseline",
         "#eff6ff", "#2563eb"),
        ("Step 2: Preprocessing & Tensor Normalization",
         "Decode RGB at native resolution (W, H) -> Bilinear resize to 352 x 352\n-> ImageNet mean/std normalization -> Transfer tensor to CUDA GPU",
         "#f0fdf4", "#16a34a"),
        ("Step 3: Synchronized FP16 AMP Forward Pass",
         "Acquire INFER_LOCK -> RAMF-Net(x, return_diag=True) under FP16 autocast\nExtract logits O1 + live Stage 1–4 RSCAF weights (alpha_k, gamma_i)",
         "#fff7ed", "#ea580c"),
        ("Step 4: Native-Resolution Upsampling & Analysis",
         "Bilinear upsample logits to (H, W) -> Sigmoid prob P1 -> Mask (P1 >= tau)\nCompute Uncertainty U = 1 - 2|P1 - 0.5|, CC lesion count (>=10 px), & GT metrics",
         "#faf5ff", "#7c3aed"),
        ("Step 5: Optional Side-by-Side Baseline Inference",
         "If compare_model selected: lazy-load baseline -> run identical FP16 inference\n-> compute baseline overlay, latency, area %, and GT Dice side by side",
         "#fefce8", "#ca8a04"),
        ("Step 6: Multi-View Rendering & Export Delivery",
         "Encode Original / Overlay / Prob / Uncertainty / Mask PNGs + JSON response\nRender interactive clinical dashboard, live RSCAF SVG chart & CSV/PNG exports",
         "#ecfeff", "#0891b2"),
    ]

    y_top = 0.815
    h_box = 0.112
    gap = 0.036
    for idx, (st_title, st_body, fc, ec) in enumerate(steps):
        y = y_top - idx * (h_box + gap)
        box(ax2, 0.05, y, 0.90, h_box, st_title, st_body, fc=fc, ec=ec,
            title_c="#0f172a", body_c="#334155", lw=1.35, title_fs=8.6, body_fs=7.3, radius=0.018)
        if idx < len(steps) - 1:
            arrow(ax2, 0.50, y - 0.004, 0.50, y - gap + 0.005, color="#475569", lw=1.4)

    fig.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.03)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig9_web_system_arch_en.{ext}", dpi=300)
    plt.close(fig)
    print("Saved fig9_web_system_arch_en.{png,pdf}")


if __name__ == "__main__":
    main()
