"""Draw publication-grade architecture diagrams for RAMF-Net (English & Chinese).

Faithfully matches `model.py` (RAMFPolypNet):
  - Shared PVTv2-B2 encoder: 4 stages (strides 4/8/16/32; 64/128/320/512 ch) -> 1x1 proj to 64 ch
  - 4 independent RSCAF heads (Residual Scale-Channel Adaptive Fusion)
  - 3 UGFSF modules (Uncertainty-Guided Frequency-Aware Spatial Fusion) at stages 3, 2, 1
  - 4 top-down RefineBlocks + 4-level Structure Loss deep supervision (w = 1.0, 0.5, 0.25, 0.25)

Outputs 300 DPI PNG, vector PDF, and SVG to `experiments/ramf_pvt_20261129/figures/`:
  - fig_arch_ramf_overall_en / _zh
  - fig_arch_ramf_modules_en / _zh
"""

from __future__ import annotations

import sys
from pathlib import Path

_EXTRA_DEPS = os.environ.get("RAMF_EXTRA_DEPS", "")
if _EXTRA_DEPS and Path(_EXTRA_DEPS).exists() and _EXTRA_DEPS not in sys.path:
    sys.path.insert(0, _EXTRA_DEPS)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

EXP_DIR = Path(__file__).resolve().parent
FIG_DIR = EXP_DIR / "figures"
DATA_ROOT = Path(os.environ.get("RAMF_DATA_ROOT", "./data")) / "TestDataset" / "Kvasir"

# Academic color palette (IEEE TMI / MICCAI pastel fills + crisp dark strokes)
C_ENC_BG, C_ENC_EC = "#DCEBF7", "#2B5B84"
C_PROJ_BG, C_PROJ_EC = "#E8EEF5", "#4A6572"
C_RSCAF_BG, C_RSCAF_EC = "#EFE6FA", "#5E35B1"
C_RSCAF_PANEL = "#F8F5FD"
C_UGFSF_BG, C_UGFSF_EC = "#FFF0DB", "#C66900"
C_DEC_BG, C_DEC_EC = "#E1F3E8", "#2E7D32"
C_HEAD_BG, C_HEAD_EC = "#FDE8E8", "#B71C1C"
C_OP_BG = "#FFFFFF"
C_GRAY_TXT = "#455A64"
C_DARK = "#1A202C"
C_ARROW = "#2D3748"
C_PURPLE = "#6A3FB5"
C_ORANGE = "#D97706"
C_GREEN = "#2E7D32"
C_RED = "#C53030"


def load_sample_thumbnails():
    img_dir = DATA_ROOT / "images"
    msk_dir = DATA_ROOT / "masks"
    if img_dir.exists() and msk_dir.exists():
        imgs = sorted(img_dir.glob("*"))
        if imgs:
            sample = imgs[min(5, len(imgs) - 1)]
            msk = msk_dir / sample.name
            if msk.exists():
                rgb = np.asarray(Image.open(sample).convert("RGB").resize((120, 120), Image.Resampling.BILINEAR))
                gt = np.asarray(Image.open(msk).convert("L").resize((120, 120), Image.Resampling.NEAREST))
                gt_bin = (gt >= 128).astype(np.uint8) * 255
                return rgb, gt_bin
    yy, xx = np.mgrid[0:120, 0:120]
    mask = (((xx - 60) / 34) ** 2 + ((yy - 60) / 28) ** 2 <= 1.0).astype(np.uint8) * 255
    rgb = np.full((120, 120, 3), [215, 130, 125], dtype=np.uint8)
    rgb[mask > 0] = [195, 85, 85]
    return rgb, mask


def set_fonts(lang: str) -> None:
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False


def rbox(ax, cx, cy, w, h, text, fc, ec, fs=8.5, fw="bold", text_color=C_DARK, lw=1.25, pad=0.06, ls="-", zorder=4):
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight=fw,
                color=text_color, linespacing=1.32, zorder=zorder + 1)
    return patch


def op_circle(ax, cx, cy, r, symbol, ec=C_DARK, fc=C_OP_BG, fs=11, zorder=6):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=zorder)
    ax.add_patch(c)
    ax.text(cx, cy - 0.01, symbol, ha="center", va="center", fontsize=fs, fontweight="bold",
            color=ec, zorder=zorder + 1)


def arrow(ax, p1, p2, color=C_ARROW, lw=1.35, ls="-", ms=11, zorder=3):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)


def polyline_arrow(ax, pts, color=C_ARROW, lw=1.35, ls="-", ms=11, zorder=3):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def save_all(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white", pad_inches=0.14)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    print(f"[ARCH] Saved {stem}.png/.pdf/.svg", flush=True)


def draw_overall(lang: str = "en") -> None:
    set_fonts(lang)
    rgb, gt_mask = load_sample_thumbnails()
    zh = (lang == "zh")

    fig, ax = plt.subplots(figsize=(17.4, 8.8))
    ax.set_xlim(0, 17.4)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    title = (
        "RAMF-Net 总体网络架构图（输入 3 × 352 × 352，总参数量 25.65M，解码器 0.80M）"
        if zh else
        "Overall Architecture of RAMF-Net (Input: 3 × 352 × 352; Total Params: 25.65M, Decoder: 0.80M)"
    )
    ax.text(8.70, 8.48, title, ha="center", va="center", fontsize=12.6, fontweight="bold", color=C_DARK)

    col_headers = [
        (1.05, "输入图像" if zh else "Input Image"),
        (3.25, "PVTv2-B2 编码器" if zh else "PVTv2-B2 Encoder"),
        (5.50, "统一通道投影" if zh else "1×1 Projection"),
        (7.75, "残差自适应多尺度融合\n(RSCAF × 4)" if zh else "Residual Adaptive Fusion\n(RSCAF × 4 Heads)"),
        (10.22, "不确定性频率融合\n(UGFSF × 3)" if zh else "Uncertainty-Freq Gate\n(UGFSF × 3 Stages)"),
        (12.68, "逐级残差解码器" if zh else "Top-Down Decoder"),
        (15.20, "四级深监督输出" if zh else "4-Level Deep Supervision"),
    ]
    for cx, txt in col_headers:
        ax.text(cx, 7.86, txt, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E3A5F")

    ys = [6.65, 5.02, 3.39, 1.76]

    # Dashed group containers
    ax.add_patch(FancyBboxPatch(
        (6.58, 1.05), 2.34, 6.32,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor=C_RSCAF_PANEL, edgecolor=C_RSCAF_EC, linewidth=1.1, linestyle="--", zorder=1
    ))
    ax.add_patch(FancyBboxPatch(
        (9.14, 2.66), 2.16, 4.71,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#FFFBF2", edgecolor=C_UGFSF_EC, linewidth=1.0, linestyle="--", zorder=1
    ))

    # Input thumbnail
    im_box = AnnotationBbox(OffsetImage(rgb, zoom=0.72), (1.05, ys[0]), frameon=True,
                            bboxprops=dict(edgecolor="#4A5568", lw=1.2), zorder=5)
    ax.add_artist(im_box)
    ax.text(1.05, 5.52, "3 × 352 × 352", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_GRAY_TXT)
    ax.text(1.05, 5.20, ("结肠镜输入图像" if zh else "Colonoscopy Input"), ha="center", va="center", fontsize=8.0, color=C_GRAY_TXT)
    arrow(ax, (1.70, ys[0]), (2.25, ys[0]), color=C_ARROW, lw=1.5)

    enc_specs = [
        ("Stage 1 ($E_1$)", "64 × 88 × 88  (↓4)"),
        ("Stage 2 ($E_2$)", "128 × 44 × 44  (↓8)"),
        ("Stage 3 ($E_3$)", "320 × 22 × 22  (↓16)"),
        ("Stage 4 ($E_4$)", "512 × 11 × 11  (↓32)"),
    ]
    res_labels = ["64×88×88", "64×44×44", "64×22×22", "64×11×11"]
    head_sub = [
        "$O_1$, $w$=1.00 (" + ("主" if zh else "Main") + ")",
        "$O_2$, $w$=0.50",
        "$O_3$, $w$=0.25",
        "$O_4$, $w$=0.25",
    ]
    up_scales = ["↑4", "↑8", "↑16", "↑32"]

    for i, y in enumerate(ys):
        st_name, st_dim = enc_specs[i]
        rbox(ax, 3.25, y, 1.88, 0.78, f"{st_name}\n{st_dim}", C_ENC_BG, C_ENC_EC, fs=8.2)
        if i < 3:
            arrow(ax, (3.25, y - 0.45), (3.25, ys[i + 1] + 0.45), color=C_ENC_EC, lw=1.5)

        rbox(ax, 5.50, y, 1.24, 0.70, f"Proj {i+1}\n1×1 Conv\n→ $F_{i+1}$ (64)", C_PROJ_BG, C_PROJ_EC, fs=7.6)
        arrow(ax, (4.25, y), (4.82, y), color=C_ARROW, lw=1.4)

        rbox(ax, 7.75, y, 1.78, 0.78, f"RSCAF-{i+1}\n4-Scale → $M_{i+1}$\n({res_labels[i]})", C_RSCAF_BG, C_RSCAF_EC, fs=7.8)

        ax.plot([6.18, 6.38], [y, y], color=C_PURPLE, lw=1.5, zorder=3)
        arrow(ax, (6.38, y), (6.80, y), color=C_PURPLE, lw=1.5)

        if i < 3:
            rbox(ax, 10.22, y, 1.66, 0.78,
                 f"UGFSF-{i+1}\n" + ("高低频不确定性门" if zh else "High/Low Freq Gate"),
                 C_UGFSF_BG, C_UGFSF_EC, fs=7.8)
            arrow(ax, (8.70, y), (9.33, y), color=C_ARROW, lw=1.4)

            op_circle(ax, 11.55, y, 0.16, "+", ec=C_GREEN, fc="#F0FFF4", fs=11)
            arrow(ax, (11.11, y), (11.37, y), color=C_ARROW, lw=1.4)
            arrow(ax, (11.73, y), (11.96, y), color=C_ARROW, lw=1.4)
        else:
            arrow(ax, (8.70, y), (11.96, y), color=C_ARROW, lw=1.4)
            ax.text(10.22, y + 0.22, ("最深层直接进入解码" if zh else "Deepest stage (no coarser logit)"),
                    ha="center", va="center", fontsize=7.6, style="italic", color=C_GRAY_TXT)

        rbox(ax, 12.74, y, 1.44, 0.78, f"Refine-{i+1}\nDW-Sep Res\n→ $D_{i+1}$ (64)", C_DEC_BG, C_DEC_EC, fs=7.8)

        # Top-down ×2 upsample from Refine_{i+1} to + node of stage i
        if i > 0:
            up_y = ys[i - 1] - 0.56
            polyline_arrow(
                ax,
                [(12.74, y + 0.45), (12.74, up_y), (11.55, up_y), (11.55, ys[i - 1] - 0.18)],
                color=C_GREEN, lw=1.45,
            )
            ax.text(12.22, up_y - 0.14, "↑2", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_GREEN)

        # Prediction head
        rbox(ax, 14.85, y, 1.48, 0.72, f"Head-{i+1} ({up_scales[i]})\n{head_sub[i]}", C_HEAD_BG, C_HEAD_EC, fs=7.5)
        arrow(ax, (13.52, y), (14.05, y), color=C_RED, lw=1.4)

        # Coarse uncertainty feedback dashed arrow from O_{i+1} into UGFSF_{i}
        if i > 0:
            fb_y = ys[i - 1] - 0.80
            polyline_arrow(
                ax,
                [(13.80, y), (13.80, fb_y), (10.22, fb_y), (10.22, ys[i - 1] - 0.45)],
                color=C_ORANGE, lw=1.35, ls="--",
            )
            ax.text(10.86, fb_y + 0.14, f"$O_{i+1} \\rightarrow P_{i+1}, U_{i}$", ha="center", va="center",
                    fontsize=7.6, fontweight="bold", color=C_ORANGE)

    # Vertical 4-scale bus
    ax.plot([6.38, 6.38], [ys[-1], ys[0]], color=C_PURPLE, lw=2.3, zorder=3)
    for y in ys:
        ax.add_patch(Circle((6.38, y), 0.055, facecolor=C_PURPLE, edgecolor="white", lw=0.8, zorder=5))
    ax.text(6.38, 0.74, ("4尺度共享总线\n{$F_1, F_2, F_3, F_4$}" if zh else "4-Scale Bus\n{$F_1, F_2, F_3, F_4$}"),
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_PURPLE)

    # Final prediction mask thumbnail
    arrow(ax, (15.65, ys[0]), (16.02, ys[0]), color=C_RED, lw=1.5)
    msk_box = AnnotationBbox(OffsetImage(gt_mask, zoom=0.56, cmap="gray"), (16.58, ys[0]), frameon=True,
                             bboxprops=dict(edgecolor=C_RED, lw=1.3), zorder=5)
    ax.add_artist(msk_box)
    ax.text(16.58, 5.72, ("推理输出\n$\\sigma(O_1)\\geq 0.5$" if zh else "Inference\n$\\sigma(O_1)\\geq 0.5$"),
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_RED)

    # Deep supervision bracket clearly separated from text
    ax.plot([15.72, 15.92, 15.92, 15.72], [ys[1], ys[1], ys[3], ys[3]], color=C_HEAD_EC, lw=1.2, ls=":")
    ax.text(16.65, 3.39, ("深监督辅助头\nStructure Loss\nwBCE + wIoU" if zh else "Deep Supervision\nStructure Loss\nwBCE + wIoU"),
            ha="center", va="center", fontsize=7.8, color=C_HEAD_EC, linespacing=1.35)

    # Bottom clean LaTeX legend bar
    legend_text = (
        "核心公式： "
        "RSCAF: $\\alpha_k = (1-\\gamma)\\cdot\\frac{1}{4} + \\gamma\\cdot\\mathrm{Softmax}_k(s)$,  "
        "$M_i = \\mathrm{Conv}(\\sum \\alpha_k \\odot \\tilde{F}_k)$   |   "
        "UGFSF: $U_i = 1 - 2|P_{i+1} - 0.5|$,  $M_i^{\\mathrm{high}} = M_i - \\mathrm{AvgPool}_{3\\times 3}(M_i)$   |   "
        "+ 逐元素相加   ↑2 双线性上采样   虚线：不确定性反馈"
        if zh else
        "Key Equations:  "
        "RSCAF: $\\alpha_k = (1-\\gamma)\\cdot\\frac{1}{4} + \\gamma\\cdot\\mathrm{Softmax}_k(s)$,  "
        "$M_i = \\mathrm{Conv}(\\sum \\alpha_k \\odot \\tilde{F}_k)$  |  "
        "UGFSF: $U_i = 1 - 2|P_{i+1} - 0.5|$,  $M_i^{\\mathrm{high}} = M_i - \\mathrm{AvgPool}_{3\\times 3}(M_i)$  |  "
        "+ Add   ↑2 Bilinear ×2   Dashed: Uncertainty Feedback"
    )
    rbox(ax, 8.70, 0.28, 16.90, 0.44, legend_text, "#F7FAFC", "#CBD5E0", fs=7.7, fw="normal", text_color="#2D3748", lw=1.0, pad=0.04)

    save_all(fig, f"fig_arch_ramf_overall_{lang}")


def draw_modules(lang: str = "en") -> None:
    set_fonts(lang)
    zh = (lang == "zh")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 7.4), gridspec_kw={"width_ratios": [1.0, 1.06]})
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 8.4)
    ax1.axis("off")

    ax2.set_xlim(0, 11.2)
    ax2.set_ylim(0, 8.4)
    ax2.axis("off")

    # =========================================================================
    # Panel (a): RSCAF Module
    # =========================================================================
    t1 = "(a) 残差式尺度-通道自适应融合模块（RSCAF）" if zh else "(a) Residual Scale-Channel Adaptive Fusion (RSCAF)"
    ax1.text(5.30, 8.10, t1, ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_DARK)
    ax1.add_patch(FancyBboxPatch(
        (0.16, 0.18), 10.28, 7.60,
        boxstyle="round,pad=0.04,rounding_size=0.20",
        facecolor="#FAF8FE", edgecolor=C_RSCAF_EC, lw=1.2, ls="--", zorder=1
    ))

    in_ys = [6.75, 5.55, 4.35, 3.15]
    in_lbls = ["$F_1$ (64, ↓4)", "$F_2$ (64, ↓8)", "$F_3$ (64, ↓16)", "$F_4$ (64, ↓32)"]
    for idx, (y, lbl) in enumerate(zip(in_ys, in_lbls)):
        rbox(ax1, 1.02, y, 1.38, 0.62, lbl, C_PROJ_BG, C_PROJ_EC, fs=7.8)
        rbox(ax1, 2.98, y, 1.76, 0.62,
             ("双线性对齐 + DWSep" if zh else "Bilinear + DWSep") + f"\n→ $\\tilde{{F}}_{idx+1}$ (64)",
             C_ENC_BG, C_ENC_EC, fs=7.4)
        arrow(ax1, (1.77, y), (2.04, y), color=C_ARROW, lw=1.3)
        ax1.plot([3.92, 4.22], [y, y], color=C_PURPLE, lw=1.35, zorder=3)

    ax1.plot([4.22, 4.22], [in_ys[-1], in_ys[0]], color=C_PURPLE, lw=2.0, zorder=3)
    ax1.text(4.22, 2.58, "Stack\n(B, 4, C, H, W)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_PURPLE)

    # Upper branch: Uniform Prior (1/4)
    rbox(ax1, 6.20, 6.75, 2.38, 0.72,
         ("等权先验分支\n$(1 - \\gamma) \\cdot \\frac{1}{4}$" if zh else "Uniform Prior Weight\n$(1 - \\gamma) \\cdot \\frac{1}{4}$"),
         "#EBF8FF", "#2B6CB0", fs=8.0)
    polyline_arrow(ax1, [(4.22, 6.75), (4.95, 6.75)], color=C_PURPLE, lw=1.4)

    # Lower branch: Global Scale-Channel Router
    rbox(ax1, 5.95, 4.82, 2.02, 0.76,
         ("全局池化统计\nGAP + GMP\n$(B,\\, 2\\cdot 4\\cdot C)$" if zh else "Global Pooling\nGAP + GMP\n$(B,\\, 2\\cdot 4\\cdot C)$"),
         C_RSCAF_BG, C_RSCAF_EC, fs=7.6)
    polyline_arrow(ax1, [(4.22, 4.82), (4.88, 4.82)], color=C_PURPLE, lw=1.4)

    rbox(ax1, 5.95, 3.40, 2.48, 0.88,
         ("通道尺度路由 MLP\nLinear → LN → ReLU → Linear\n(末层零初始化 Zero-Init)" if zh else "Scale-Channel MLP\nLinear → LN → ReLU → Linear\n(Zero-Init Final Layer)"),
         C_RSCAF_BG, C_RSCAF_EC, fs=7.3)
    arrow(ax1, (5.95, 4.38), (5.95, 3.90), color=C_PURPLE, lw=1.4)

    rbox(ax1, 5.95, 1.98, 2.48, 0.78,
         ("跨尺度 Softmax + 残差缩放\n$\\gamma \\cdot \\mathrm{Softmax}_k(s) \\in \\mathbb{R}^{4\\times C}$\n$\\gamma = \\sigma(g) \\in (0, 1)$" if zh else "Scale Softmax + Scaling\n$\\gamma \\cdot \\mathrm{Softmax}_k(s) \\in \\mathbb{R}^{4\\times C}$\n$\\gamma = \\sigma(g) \\in (0, 1)$"),
         "#F3E8FF", C_RSCAF_EC, fs=7.4)
    arrow(ax1, (5.95, 2.90), (5.95, 2.43), color=C_PURPLE, lw=1.4)

    # Combine uniform prior + adaptive weights -> alpha_k
    op_circle(ax1, 8.28, 5.65, 0.22, "+", ec=C_PURPLE, fc="white", fs=12)
    polyline_arrow(ax1, [(7.45, 6.75), (8.28, 6.75), (8.28, 5.90)], color="#2B6CB0", lw=1.4)
    polyline_arrow(ax1, [(7.25, 1.98), (7.74, 1.98), (7.74, 5.65), (8.03, 5.65)], color=C_PURPLE, lw=1.4)
    ax1.text(9.42, 5.65, "$\\alpha_k \\in \\mathbb{R}^{4\\times C}$\n$\\sum_k \\alpha_k = 1$", ha="center", va="center",
             fontsize=7.8, fontweight="bold", color=C_PURPLE)

    # Weighted fusion multiply + sum (clean "×" inside circle, zero missing glyphs)
    op_circle(ax1, 8.28, 4.30, 0.22, "×", ec=C_DARK, fc="white", fs=13)
    arrow(ax1, (8.28, 5.40), (8.28, 4.55), color=C_PURPLE, lw=1.4)
    polyline_arrow(ax1, [(4.22, 4.30), (4.54, 4.30), (4.54, 5.82), (7.48, 5.82), (7.48, 4.30), (8.03, 4.30)],
                   color=C_ARROW, lw=1.2, ls=":")
    ax1.text(6.02, 5.99, ("对齐特征 $\\tilde{F}_k$ (残差捷径)" if zh else "Aligned $\\tilde{F}_k$ Shortcut"),
             ha="center", va="center", fontsize=7.3, color=C_GRAY_TXT)

    # Output Conv
    rbox(ax1, 9.02, 2.82, 2.28, 0.80,
         ("加权求和 + 3×3 Conv\nBN + ReLU\n→ $M_i$ (64×$H_i$×$W_i$)" if zh else "Sum + 3×3 Conv\nBN + ReLU\n→ $M_i$ (64×$H_i$×$W_i$)"),
         C_DEC_BG, C_DEC_EC, fs=7.5)
    arrow(ax1, (8.28, 4.05), (8.28, 3.28), color=C_ARROW, lw=1.4)

    note_a = (
        "设计要点：① 末层零初始化保证起点严格等价于固定等权(1/4)且路由梯度最大；\n"
        "② 全局池化统计量替代逐像素 Softmax，显著抑制跨中心光照/纹理过拟合。"
        if zh else
        "Key Properties: (1) Zero-init router starts strictly at 1/4 uniform fusion with maximal gradient;\n"
        "(2) Global pooled routing replaces pixel-wise Softmax, curbing cross-center texture overfitting."
    )
    rbox(ax1, 5.30, 0.72, 9.76, 0.74, note_a, "#FFFFFF", "#D6BCFA", fs=7.5, fw="normal", text_color="#3B2366", lw=0.95, pad=0.05)

    # =========================================================================
    # Panel (b): UGFSF Module
    # =========================================================================
    t2 = "(b) 不确定性引导频率感知空间融合模块（UGFSF）" if zh else "(b) Uncertainty-Guided Frequency-Aware Spatial Fusion (UGFSF)"
    ax2.text(5.60, 8.10, t2, ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_DARK)
    ax2.add_patch(FancyBboxPatch(
        (0.16, 0.18), 10.88, 7.60,
        boxstyle="round,pad=0.04,rounding_size=0.20",
        facecolor="#FFFDF7", edgecolor=C_UGFSF_EC, lw=1.2, ls="--", zorder=1
    ))

    # Inputs on left
    rbox(ax2, 1.18, 5.60, 1.66, 0.78,
         ("多尺度特征 $M_i$\n64 × $H_i$ × $W_i$" if zh else "Fused Feature $M_i$\n64 × $H_i$ × $W_i$"),
         C_RSCAF_BG, C_RSCAF_EC, fs=7.8)
    rbox(ax2, 1.18, 2.55, 1.66, 0.88,
         ("深层粗预测 $O_{i+1}$\n双线性插值 + $\\sigma$\n→ $P_{i+1}$" if zh else "Coarse Logit $O_{i+1}$\nBilinear + $\\sigma$\n→ $P_{i+1}$"),
         C_HEAD_BG, C_HEAD_EC, fs=7.6)

    # Uncertainty calculation box (wider so zero overflow)
    rbox(ax2, 3.48, 2.55, 2.08, 0.80,
         ("边界不确定性图\n$U_i = 1 - 2|P_{i+1}-0.5|$" if zh else "Uncertainty Map\n$U_i = 1 - 2|P_{i+1}-0.5|$"),
         C_UGFSF_BG, C_UGFSF_EC, fs=7.5)
    arrow(ax2, (2.07, 2.55), (2.38, 2.55), color=C_ORANGE, lw=1.4)

    # Frequency decomposition
    rbox(ax2, 3.38, 4.72, 1.66, 0.68, "3×3 AvgPool\n→ $M_i^{\\mathrm{low}}$", C_ENC_BG, C_ENC_EC, fs=7.8)
    op_circle(ax2, 3.38, 6.22, 0.20, "−", ec=C_DARK, fc="white", fs=13)
    ax2.text(3.38, 6.72, "$M_i^{\\mathrm{high}} = M_i - M_i^{\\mathrm{low}}$", ha="center", va="center",
             fontsize=7.8, fontweight="bold", color=C_DARK)

    polyline_arrow(ax2, [(2.07, 5.60), (2.34, 5.60), (2.34, 6.22), (3.15, 6.22)], color=C_ARROW, lw=1.35)
    polyline_arrow(ax2, [(2.07, 5.60), (2.34, 5.60), (2.34, 4.72), (2.49, 4.72)], color=C_ARROW, lw=1.35)
    arrow(ax2, (3.38, 5.12), (3.38, 5.99), color=C_ENC_EC, lw=1.35)

    # High-freq uncertainty spatial gate (wider box)
    rbox(ax2, 6.22, 6.32, 2.68, 0.90,
         ("高频不确定性空间门 $G_{\\mathrm{high}}$\nCat[$U_i$, Mean$|H|$, Max$|H|$]\nConv3×3→$\\sigma\\cdot(0.5+0.5U_i)$" if zh else "High-Freq Gate $G_{\\mathrm{high}}$\nCat[$U_i$, Mean$|H|$, Max$|H|$]\nConv3×3→$\\sigma\\cdot(0.5+0.5U_i)$"),
         C_UGFSF_BG, C_UGFSF_EC, fs=7.3)
    arrow(ax2, (3.61, 6.22), (4.82, 6.22), color=C_ARROW, lw=1.35)
    polyline_arrow(ax2, [(4.58, 2.55), (4.76, 2.55), (4.76, 5.66), (5.50, 5.66), (5.50, 5.81)], color=C_ORANGE, lw=1.35, ls="--")

    # Low-freq semantic gate (wider box)
    rbox(ax2, 6.22, 4.25, 2.68, 0.90,
         ("低频语义空间门 $G_{\\mathrm{low}}$\nCat[$P_{i+1}$, $1-P_{i+1}$, Mean($L$)]\nConv3×3 → BN → Conv3×3 → $\\sigma$" if zh else "Low-Freq Semantic Gate $G_{\\mathrm{low}}$\nCat[$P_{i+1}$, $1-P_{i+1}$, Mean($L$)]\nConv3×3 → BN → Conv3×3 → $\\sigma$"),
         "#EBF8FF", "#2B6CB0", fs=7.3)
    polyline_arrow(ax2, [(4.27, 4.72), (4.52, 4.72), (4.52, 4.25), (4.82, 4.25)], color=C_ENC_EC, lw=1.35)
    polyline_arrow(ax2, [(1.18, 2.05), (1.18, 1.56), (6.22, 1.56), (6.22, 3.74)], color=C_RED, lw=1.35, ls="--")
    ax2.text(3.95, 1.74, "$P_{i+1},\\;\\; 1 - P_{i+1}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_RED)

    # Gated projections & residual fusion on right
    rbox(ax2, 9.20, 6.32, 2.04, 0.72, "$G_{\\mathrm{high}} \\odot$\nConv3×3($M_i^{\\mathrm{high}}$)", C_UGFSF_BG, C_UGFSF_EC, fs=7.6)
    rbox(ax2, 9.20, 4.25, 2.04, 0.72, "$G_{\\mathrm{low}} \\odot$\nConv3×3($M_i^{\\mathrm{low}}$)", "#EBF8FF", "#2B6CB0", fs=7.6)
    arrow(ax2, (7.62, 6.32), (8.12, 6.32), color=C_ORANGE, lw=1.35)
    arrow(ax2, (7.62, 4.25), (8.12, 4.25), color="#2B6CB0", lw=1.35)

    op_circle(ax2, 9.20, 5.29, 0.21, "+", ec=C_DARK, fc="white", fs=12)
    arrow(ax2, (9.20, 5.90), (9.20, 5.53), color=C_ARROW, lw=1.3)
    arrow(ax2, (9.20, 4.67), (9.20, 5.05), color=C_ARROW, lw=1.3)

    rbox(ax2, 9.15, 2.86, 2.40, 0.86,
         ("残差投影融合\n1×1 Conv + BN($\\gamma_0$=0.01)\n+ $M_i$ 捷径 → ReLU → $\\tilde{M}_i$" if zh else "Residual Projection\n1×1 Conv + BN($\\gamma_0$=0.01)\n+ $M_i$ Skip → ReLU → $\\tilde{M}_i$"),
         C_DEC_BG, C_DEC_EC, fs=7.4)
    polyline_arrow(ax2, [(9.44, 5.29), (10.58, 5.29), (10.58, 2.86), (10.41, 2.86)], color=C_ARROW, lw=1.35)

    # Identity skip from M_i top
    polyline_arrow(ax2, [(1.18, 6.06), (1.18, 7.26), (10.76, 7.26), (10.76, 2.15), (9.15, 2.15), (9.15, 2.37)],
                   color=C_GREEN, lw=1.35, ls="-.")
    ax2.text(6.00, 7.42, ("恒等残差捷径 $M_i$（保障训练稳定收敛）" if zh else "Identity Residual Skip $M_i$ (Stable Convergence)"),
             ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_GREEN)

    note_b = (
        "设计要点：① 3×3 平均池化差分无参拆解高低频，无需外挂易冲突的边界监督分支；\n"
        "② 仅在高不确定性边界区($U_i$ 高)放行高频细节，同时抑制非息肉黏膜反光与褶皱噪声。"
        if zh else
        "Key Properties: (1) Parameter-free 3×3 AvgPool residual decomposes high/low frequencies without boundary-loss conflict;\n"
        "(2) Selectively injects high-frequency contours at uncertain edges (high $U_i$) while suppressing mucosal glare."
    )
    rbox(ax2, 5.60, 0.72, 10.36, 0.74, note_b, "#FFFFFF", "#F6AD55", fs=7.4, fw="normal", text_color="#7B341E", lw=0.95, pad=0.05)

    plt.subplots_adjust(wspace=0.05)
    save_all(fig, f"fig_arch_ramf_modules_{lang}")


def main() -> None:
    for lang in ("en", "zh"):
        draw_overall(lang)
        draw_modules(lang)


if __name__ == "__main__":
    main()
