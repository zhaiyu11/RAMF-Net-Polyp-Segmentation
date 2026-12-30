"""Generate pure-English publication-grade versions of fig6, fig7, and fig8
(so all 10 thesis figures are 100% English as requested: '图表为英文，其它为中文').

Outputs in figures/:
- fig6_dataset_challenges_dist_en.{png,pdf}
- fig7_ugfsf_mechanism_en.{png,pdf}
- fig8_comparison_pareto_en.{png,pdf}
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

_EXTRA_DEPS = os.environ.get("RAMF_EXTRA_DEPS", "")
if _EXTRA_DEPS and Path(_EXTRA_DEPS).exists() and _EXTRA_DEPS not in sys.path:
    sys.path.insert(0, _EXTRA_DEPS)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
import torch
import torch.nn.functional as F

from model import RAMFPolypNet
from train import DEFAULT_DATA_ROOT, collect_pairs, compute_image_metrics, pil_to_tensor_norm

FIG_DIR = EXP_DIR / "figures"
RUNS_DIR = EXP_DIR / "runs"

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})


def overlay_contour(rgb: np.ndarray, mask: np.ndarray, color=(56, 220, 255), thick: int = 2) -> np.ndarray:
    out = rgb.copy()
    m = mask.astype(bool)
    cnt = binary_dilation(m, iterations=thick) ^ binary_erosion(m, iterations=1)
    out[cnt] = np.array(color, dtype=np.uint8)
    return out


def overlay_pred_gt(rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    p = pred.astype(bool)
    g = gt.astype(bool)
    out[p] = out[p] * 0.62 + np.array([16.0, 200.0, 130.0], dtype=np.float32) * 0.38
    p_cnt = binary_dilation(p, iterations=2) ^ binary_erosion(p, iterations=1)
    g_cnt = binary_dilation(g, iterations=1) ^ binary_erosion(g, iterations=1)
    out[p_cnt] = np.array([255.0, 230.0, 40.0], dtype=np.float32)
    out[g_cnt] = np.array([56.0, 210.0, 255.0], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def make_fig6_en() -> None:
    test_root = DEFAULT_DATA_ROOT / "TestDataset"
    ds_specs = [
        ("Kvasir", "Kvasir-SEG\n(Seen · Large/Diverse)", 0, "#2563eb"),
        ("CVC-ClinicDB", "CVC-ClinicDB\n(Seen · Specular Glare)", 2, "#0891b2"),
        ("CVC-ColonDB", "CVC-ColonDB\n(Unseen · Weak Edge)", 12, "#d97706"),
        ("CVC-300", "CVC-300\n(Unseen · Color Shift)", 4, "#7c3aed"),
        ("ETIS-LaribPolypDB", "ETIS-Larib\n(Unseen · Tiny Polyp)", 3, "#dc2626"),
    ]
    short_names = ["Kvasir-SEG\n(n=100)", "ClinicDB\n(n=62)", "ColonDB\n(n=380)", "CVC-300\n(n=60)", "ETIS-Larib\n(n=196)"]

    area_lists: List[List[float]] = []
    bucket_pcts: List[List[float]] = []
    sample_imgs: List[Tuple[np.ndarray, str, float]] = []

    for ds_dir_name, tag, sample_idx, _ in ds_specs:
        pairs = collect_pairs(test_root / ds_dir_name / "images", test_root / ds_dir_name / "masks")
        ratios = []
        for idx, (key, ip, mp) in enumerate(pairs):
            m = (np.asarray(Image.open(mp).convert("L")) >= 128).astype(np.uint8)
            pct = float(m.mean() * 100.0)
            ratios.append(pct)
            if idx == sample_idx:
                rgb = np.asarray(Image.open(ip).convert("RGB"))
                sample_imgs.append((overlay_contour(rgb, m, color=(56, 225, 255), thick=2), f"{tag}\nArea {pct:.1f}%", pct))
        arr = np.array(ratios, dtype=np.float32)
        area_lists.append(ratios)
        bucket_pcts.append([
            float((arr < 2.0).mean() * 100.0),
            float(((arr >= 2.0) & (arr < 5.0)).mean() * 100.0),
            float(((arr >= 5.0) & (arr < 15.0)).mean() * 100.0),
            float((arr >= 15.0).mean() * 100.0),
        ])

    fig = plt.figure(figsize=(13.6, 8.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.32], hspace=0.36)

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.08)
    for i, (img, cap, _) in enumerate(sample_imgs):
        ax = fig.add_subplot(gs_top[0, i])
        ax.imshow(img)
        ax.set_title(cap, fontsize=9.0, fontweight="bold", color="#0f172a", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ds_specs[i][3])
            sp.set_linewidth(1.8)

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.15, 1.0], wspace=0.22)

    ax1 = fig.add_subplot(gs_bot[0, 0])
    positions = np.arange(1, 6)
    bp = ax1.boxplot(
        area_lists, positions=positions, widths=0.46, patch_artist=True, showfliers=False,
        medianprops=dict(color="#0f172a", linewidth=1.8),
        whiskerprops=dict(color="#475569", linewidth=1.1),
        capprops=dict(color="#475569", linewidth=1.1),
    )
    rng = np.random.default_rng(42)
    for i, (box, vals) in enumerate(zip(bp["boxes"], area_lists)):
        c = ds_specs[i][3]
        box.set_facecolor(c)
        box.set_alpha(0.28)
        box.set_edgecolor(c)
        box.set_linewidth(1.4)
        xs = positions[i] + rng.uniform(-0.15, 0.15, size=len(vals))
        ax1.scatter(xs, vals, s=8, color=c, alpha=0.45, edgecolors="none", zorder=2)
        med = float(np.median(vals))
        ax1.text(positions[i], 115.0, f"Median\n{med:.1f}%", ha="center", va="bottom",
                 fontsize=8.2, color="#1e293b", fontweight="bold")

    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 320)
    ax1.axhline(2.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(3.92, 0.115, "Red Dashed: Tiny-Polyp Threshold (2%)", fontsize=8.2, color="#b91c1c", ha="center",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#fca5a5", alpha=0.92, lw=0.7))
    ax1.set_xticks(positions)
    ax1.set_xticklabels(short_names, fontsize=8.8)
    ax1.set_ylabel("Polyp Area Ratio (%, Log Scale)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(b) Polyp Area-Ratio Distribution Across 5 Benchmarks (n = 798)", fontsize=10.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2 = fig.add_subplot(gs_bot[0, 1])
    b_arr = np.array(bucket_pcts)
    bucket_labels = ["Tiny (<2%)", "Small (2%–5%)", "Medium (5%–15%)", "Large (>=15%)"]
    bucket_colors = ["#ef4444", "#f59e0b", "#3b82f6", "#10b981"]
    x = np.arange(5)
    bottom = np.zeros(5)
    for bi in range(4):
        vals = b_arr[:, bi]
        ax2.bar(x, vals, width=0.56, bottom=bottom, color=bucket_colors[bi],
                edgecolor="#ffffff", linewidth=0.9, label=bucket_labels[bi])
        for xi, v in enumerate(vals):
            if v >= 10.5:
                ax2.text(xi, bottom[xi] + v / 2.0, f"{v:.0f}%", ha="center", va="center",
                         fontsize=8.4, color="#ffffff", fontweight="bold")
        bottom += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Proportion of Samples (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(c) Cross-Center Multi-Scale Composition Shift", fontsize=10.3, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("(a) Representative Visual Challenges (Cyan: Ground-Truth Contour) and Cross-Center Scale Shift Across Five Benchmarks",
                 fontsize=11.6, fontweight="bold", y=0.975, color="#0f172a")
    fig.subplots_adjust(left=0.058, right=0.98, top=0.84, bottom=0.14)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig6_dataset_challenges_dist_en.{ext}", dpi=300)
    plt.close(fig)
    print("Saved fig6_dataset_challenges_dist_en.{png,pdf}")


@torch.no_grad()
def make_fig7_en() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = RUNS_DIR / "ramf_full_seed42" / "best.pt"
    model = RAMFPolypNet("ramf_full", channels=64, pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    captured: Dict[str, torch.Tensor] = {}

    def pre_hook(_mod, inp):
        captured["m1"] = inp[0].detach()
        captured["o2"] = inp[1].detach()

    handle = model.ugfsf[2].register_forward_pre_hook(pre_hook)
    test_root = DEFAULT_DATA_ROOT / "TestDataset"
    cases = [
        ("ETIS-LaribPolypDB", 3, "ETIS-Larib\n(Unseen Tiny)"),
        ("CVC-ColonDB", 12, "CVC-ColonDB\n(Unseen Weak Edge)"),
    ]

    fig, axes = plt.subplots(2, 6, figsize=(15.0, 5.4))
    col_titles = [
        "1. Input + GT Contour",
        r"2. Low-Freq $\|M_1^{\mathrm{low}}\|$",
        r"3. High-Freq $\|M_1^{\mathrm{high}}\|$",
        r"4. Uncertainty $U_1$",
        r"5. High-Freq Gate $G_{\mathrm{high}}$",
        r"6. Refined $P_1$ & Contour",
    ]

    ug = model.ugfsf[2]
    for row_i, (ds_name, idx, row_lbl) in enumerate(cases):
        pairs = collect_pairs(test_root / ds_name / "images", test_root / ds_name / "masks")
        key, ip, mp = pairs[idx]
        rgb_pil = Image.open(ip).convert("RGB")
        w_orig, h_orig = rgb_pil.size
        rgb_arr = np.asarray(rgb_pil)
        gt_bin = (np.asarray(Image.open(mp).convert("L")) >= 128).astype(np.uint8)

        x = pil_to_tensor_norm(rgb_pil.resize((352, 352), Image.Resampling.BILINEAR)).unsqueeze(0).to(device)
        captured.clear()
        outs = model(x)
        prob = torch.sigmoid(F.interpolate(outs[0].float(), size=(h_orig, w_orig), mode="bilinear", align_corners=False))[0, 0].cpu().numpy()
        pred_bin = (prob >= 0.5).astype(np.uint8)
        m = compute_image_metrics(pred_bin, gt_bin, compute_bf1=True)

        m1 = captured["m1"]
        o2 = captured["o2"]
        prob_c = torch.sigmoid(F.interpolate(o2, size=m1.shape[-2:], mode="bilinear", align_corners=False))
        unc = 1.0 - 2.0 * torch.abs(prob_c - 0.5)
        low = F.avg_pool2d(m1, kernel_size=3, stride=1, padding=1)
        high = m1 - low
        high_abs = high.abs()
        high_in = torch.cat([unc, high_abs.mean(dim=1, keepdim=True), high_abs.amax(dim=1, keepdim=True)], dim=1)
        g_high = ug.high_gate(high_in) * (0.5 + 0.5 * unc)

        def to_orig(t_2d: torch.Tensor) -> np.ndarray:
            return F.interpolate(t_2d, size=(h_orig, w_orig), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

        panels = [
            (overlay_contour(rgb_arr, gt_bin, color=(56, 225, 255), thick=2), None, f"Case #{key}"),
            (norm01(to_orig(low.norm(dim=1, keepdim=True))), "viridis", "Smooth Semantic Body"),
            (norm01(to_orig(high.norm(dim=1, keepdim=True))), "magma", "Raw Edges & Glare Noise"),
            (np.clip(to_orig(unc), 0.0, 1.0), "inferno", r"$1 - 2|P_2 - 0.5|$"),
            (norm01(to_orig(g_high)), "plasma", "Contour-Focused Gate"),
            (overlay_pred_gt(rgb_arr, pred_bin, gt_bin), None, f"Dice {m['dice']*100:.1f}% | BF1 {m['bf1']*100:.1f}%"),
        ]

        for col_j, (img_data, cmap, sub_lbl) in enumerate(panels):
            ax = axes[row_i, col_j]
            if cmap is None:
                ax.imshow(img_data)
            else:
                ax.imshow(img_data, cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)
            ax.set_xlabel(sub_lbl, fontsize=8.8, color="#334155", labelpad=4)
            if col_j == 0:
                ax.set_ylabel(row_lbl, fontsize=9.6, fontweight="bold", color="#0f294a", labelpad=6)

    handle.remove()
    fig.suptitle("Stage-1 UGFSF Frequency Decomposition and Boundary Uncertainty Gating (Yellow: Prediction; Cyan: Ground Truth)",
                 fontsize=11.6, fontweight="bold", y=0.985, color="#0f172a")
    fig.subplots_adjust(left=0.058, right=0.988, top=0.87, bottom=0.07, wspace=0.07, hspace=0.22)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig7_ugfsf_mechanism_en.{ext}", dpi=300)
    plt.close(fig)
    print("Saved fig7_ugfsf_mechanism_en.{png,pdf}")


def make_fig8_en() -> None:
    csv_path = RUNS_DIR / "comparison_summary_seed42.csv"
    rows = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["model"]] = r

    order = ["unetpp", "unet", "att_unet", "deeplabv3p", "ramf_full"]
    short_lbl = ["UNet++", "U-Net", "Att U-Net", "DeepLabV3+", "RAMF-Net (Ours)"]
    colors = ["#94a3b8", "#64748b", "#38bdf8", "#f59e0b", "#1d4ed8"]

    metrics_cols = [
        ("Kvasir_mDice", "Kvasir"),
        ("CVC-ClinicDB_mDice", "ClinicDB"),
        ("CVC-ColonDB_mDice", "ColonDB*"),
        ("CVC-300_mDice", "CVC-300*"),
        ("ETIS-LaribPolypDB_mDice", "ETIS*"),
        ("unseen3_mDice", "Unseen-3"),
        ("mean5_mDice", "5-Avg"),
    ]

    fig = plt.figure(figsize=(14.4, 5.7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.48, 1.0], wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(metrics_cols))
    n_m = len(order)
    w = 0.155
    for mi, mkey in enumerate(order):
        vals = [float(rows[mkey][col]) for col, _ in metrics_cols]
        offset = (mi - (n_m - 1) / 2.0) * w
        bars = ax1.bar(
            x + offset, vals, width=w * 0.94, color=colors[mi],
            edgecolor="#0f172a" if mkey == "ramf_full" else "#ffffff",
            linewidth=1.0 if mkey == "ramf_full" else 0.5,
            label=short_lbl[mi], zorder=3,
        )
        if mkey == "ramf_full":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.9, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")

    ax1.axvline(4.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics_cols], fontsize=9.0, fontweight="bold")
    ax1.set_ylim(38, 100)
    ax1.set_ylabel("mDice (%)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(a) Same-Protocol Five-Model mDice Comparison (* Unseen Centers)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    xs_p = [float(rows[m]["params_total"]) / 1e6 for m in order]
    ys_u = [float(rows[m]["unseen3_mDice"]) for m in order]
    bf1s = [float(rows[m]["mean5_BF1"]) for m in order]
    avg5 = [float(rows[m]["mean5_mDice"]) for m in order]

    ax2.axvspan(4, 28, ymin=0.69, ymax=1.0, color="#dbeafe", alpha=0.35, zorder=0)
    ax2.text(15.5, 86.2, "Pareto-Optimal Region", ha="center", va="center",
             fontsize=8.8, color="#1d4ed8", fontweight="bold")

    for i, mkey in enumerate(order):
        is_ours = (mkey == "ramf_full")
        ax2.scatter(
            xs_p[i], ys_u[i], s=330 if is_ours else 185, c=colors[i],
            marker="*" if is_ours else "o",
            edgecolors="#0f172a", linewidths=1.3 if is_ours else 0.9, zorder=5,
        )

    ann_pos = {
        "unetpp": (13.8, 56.2, "center"),
        "unet": (17.2, 67.2, "center"),
        "att_unet": (37.2, 57.2, "center"),
        "deeplabv3p": (31.5, 72.3, "center"),
        "ramf_full": (35.8, 84.0, "center"),
    }
    for i, mkey in enumerate(order):
        tx, ty, ha = ann_pos[mkey]
        txt = f"{short_lbl[i]}\n{xs_p[i]:.1f}M | U3: {ys_u[i]:.2f}%\n5-Avg: {avg5[i]:.1f}% | BF1: {bf1s[i]:.1f}%"
        ax2.annotate(
            txt, xy=(xs_p[i], ys_u[i]), xytext=(tx, ty),
            fontsize=7.9, ha=ha, va="center",
            fontweight="bold" if mkey == "ramf_full" else "normal",
            color="#1e3a8a" if mkey == "ramf_full" else "#1e293b",
            bbox=dict(boxstyle="round,pad=0.26", fc="#eff6ff" if mkey == "ramf_full" else "#ffffff",
                      ec="#1d4ed8" if mkey == "ramf_full" else "#94a3b8", alpha=0.95, lw=1.1 if mkey == "ramf_full" else 0.75),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85, shrinkA=4, shrinkB=6),
            zorder=6,
        )

    dl_x, dl_y = xs_p[3], ys_u[3]
    rm_x, rm_y = xs_p[4], ys_u[4]
    ax2.annotate(
        "", xy=(rm_x + 0.6, rm_y - 0.9), xytext=(dl_x - 0.5, dl_y + 0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.7, ls="--", connectionstyle="arc3,rad=0.14"),
        zorder=4,
    )
    ax2.text(39.4, 77.6, "+12.77% Unseen-3\n-36.4% Params",
             ha="center", va="center", fontsize=8.2, fontweight="bold", color="#b91c1c",
             bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.85), zorder=7)

    ax2.set_xlim(4, 46.5)
    ax2.set_ylim(53, 88.5)
    ax2.set_xlabel("Total Parameters (Million)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Unseen-3 Mean mDice (%)", fontsize=10.0, fontweight="bold")
    ax2.set_title("(b) Cross-Center Generalization vs. Parameter Efficiency", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.048, right=0.985, top=0.89, bottom=0.18)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig8_comparison_pareto_en.{ext}", dpi=300)
    plt.close(fig)
    print("Saved fig8_comparison_pareto_en.{png,pdf}")


if __name__ == "__main__":
    make_fig6_en()
    make_fig7_en()
    make_fig8_en()
    print("ALL 3 ENGLISH EXTRA FIGURES GENERATED.")
