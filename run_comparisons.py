"""Unit checks, sequential execution, and unified comparison report for 4 classic baselines vs RAMF-Net."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from baselines import BASELINE_MODELS, build_baseline
from train import SIZE_BINS, TEST_DATASETS
from train_baselines import compute_loss

MODEL_LABELS = {
    "unet": "U-Net (Original)",
    "att_unet": "Attention U-Net (Original)",
    "unetpp": "UNet++ (Original)",
    "deeplabv3p": "DeepLabV3+ (ResNet-50)",
    "ramf_full": "RAMF-Net (Ours, PVTv2-B2)",
}


def run_unit_checks(exp_root: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Checking 4 original comparative baselines on {device}...", flush=True)
    check_info = {}
    for name in BASELINE_MODELS:
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = build_baseline(name, pretrained=True).to(device)
        params_total = sum(p.numel() for p in model.parameters())

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        for sz in (288, 352, 416):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(8, 3, sz, sz, device=device)
            y = (torch.rand(8, 1, sz, sz, device=device) > 0.7).float()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outs = model(x)
                assert all(o.shape == (8, 1, sz, sz) for o in outs)
                loss = compute_loss(outs, y)
            scaler.scale(loss).backward()
            if sz == 416:
                for pname, p in model.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {name}.{pname}"
            scaler.step(opt)
            scaler.update()

        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0

        model.eval()
        x1 = torch.randn(1, 3, 352, 352, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            for _ in range(5):
                _ = model(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                _ = model(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fps = 30.0 / (time.perf_counter() - t0)

        check_info[name] = {
            "params_total": params_total,
            "peak_vram_gb_bs8_416": round(peak_gb, 3),
            "fps_352_amp": round(fps, 1),
        }
        print(
            f"[PASS] {name:12s} | total={params_total:,} "
            f"| peakVRAM@bs8,416={peak_gb:.2f} GB | FPS@352={fps:.1f}",
            flush=True,
        )
        del model, opt, scaler

    out_p = exp_root.parent / "baselines_check_summary.json"
    out_p.write_text(json.dumps(check_info, indent=2), encoding="utf-8")


def generate_comparison_report(exp_root: Path, seed: int) -> None:
    entries = []
    for name in BASELINE_MODELS:
        p = exp_root / f"cmp_{name}_seed{seed}" / "test_results.json"
        if p.exists():
            entries.append((name, json.loads(p.read_text(encoding="utf-8"))))
    ramf_p = exp_root / f"ramf_full_seed{seed}" / "test_results.json"
    if ramf_p.exists():
        entries.append(("ramf_full", json.loads(ramf_p.read_text(encoding="utf-8"))))

    if not entries:
        return

    # Save CSV
    csv_path = exp_root / f"comparison_summary_seed{seed}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = [
            "model", "best_epoch", "best_val_mDice", "params_total", "train_min",
            "mean5_mDice", "unseen3_mDice", "weighted_798_mDice", "mean5_mIoU", "mean5_BF1",
        ]
        for ds in TEST_DATASETS:
            cols.extend([f"{ds}_mDice", f"{ds}_mIoU", f"{ds}_BF1"])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name, data in entries:
            b = data["best_val_test"]
            agg = b["aggregates"]
            row = {
                "model": name,
                "best_epoch": data["best_epoch"],
                "best_val_mDice": round(data["best_val_mDice"] * 100, 2),
                "params_total": data["params_total"],
                "train_min": round(data["total_train_sec"] / 60.0, 2),
                "mean5_mDice": round(agg["mean5_mDice"] * 100, 2),
                "unseen3_mDice": round(agg["unseen3_mDice"] * 100, 2),
                "weighted_798_mDice": round(agg["weighted_798_mDice"] * 100, 2),
                "mean5_mIoU": round(agg["mean5_mIoU"] * 100, 2),
                "mean5_BF1": round(agg["mean5_BF1"] * 100, 2),
            }
            for ds in TEST_DATASETS:
                d = b["datasets"][ds]
                row[f"{ds}_mDice"] = round(d["mDice"] * 100, 2)
                row[f"{ds}_mIoU"] = round(d["mIoU"] * 100, 2)
                row[f"{ds}_BF1"] = round(d["BF1"] * 100, 2)
            w.writerow(row)

    # Save Markdown report
    lines = [
        f"# 方案 A（RAMF-Net）与 4 个经典分割模型同协议对比实验报告（seed={seed}）",
        "",
        "## 1. 统一实验协议说明",
        "",
        "- **对比模型**：4 个经典医学/语义分割原版代表模型（保留各自原生编码器与官方结构）：",
        "  1. `U-Net (Original)`（MICCAI 2015）：原版 5 级纯卷积编码器-解码器（64→1024）；",
        "  2. `Attention U-Net (Original)`（MIDL 2018）：原版 5 级纯卷积 + 4 级加性空间注意力门控；",
        "  3. `UNet++ (Original)`（DLMIA 2018 / TMI 2019）：原版密集嵌套多尺度跳跃连接（32→512）+ 四级深监督；",
        "  4. `DeepLabV3+ (ResNet-50)`（ECCV 2018）：原版空洞 ResNet-50（OS=16）+ ASPP（rates=6,12,18）+ 低层特征融合；",
        "  5. **`RAMF-Net (Ours)`**：PVTv2-B2 + 残差式解耦尺度-通道自适应融合（RSCAF）+ 不确定性引导频率空间融合（UGFSF）。",
        "- **完全一致的数据与训练协议**：同一 `split_seed42.json`（1,305 训练 / 145 验证，SHA256 `2988adcc373c`），50 轮，batch 8，多尺度 `[288, 352, 416]`，一致的几何与光度增强，AdamW（`lr=1e-4, wd=1e-4`）+ CosineAnnealingLR，`Structure Loss (wBCE + wIoU)`，严格按验证集最高 mDice 选模。",
        "- **统一评估口径**：5 个公开测试集（798 张）原生分辨率，双线性插值 logits，`sigmoid >= 0.5`，**不做逐图 min-max 归一化**。",
        "",
        "## 2. 主结果：五数据集 mDice（%，最佳验证检查点）",
        "",
        "| 模型 | 参数量 | 最佳轮次 | Kvasir (100) | ClinicDB (62) | ColonDB (380) | CVC-300 (60) | ETIS (196) | 跨库3均值 | 五库均值 | 798图加权 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in entries:
        b = data["best_val_test"]
        ds_map = b["datasets"]
        agg = b["aggregates"]
        tot_m = data["params_total"] / 1e6
        lbl = f"**{MODEL_LABELS[name]}**" if name == "ramf_full" else MODEL_LABELS[name]
        lines.append(
            f"| {lbl} | {tot_m:.2f}M | {data['best_epoch']} "
            f"| {ds_map['Kvasir']['mDice']*100:.2f} | {ds_map['CVC-ClinicDB']['mDice']*100:.2f} "
            f"| {ds_map['CVC-ColonDB']['mDice']*100:.2f} | {ds_map['CVC-300']['mDice']*100:.2f} "
            f"| {ds_map['ETIS-LaribPolypDB']['mDice']*100:.2f} "
            f"| **{agg['unseen3_mDice']*100:.2f}** | **{agg['mean5_mDice']*100:.2f}** | {agg['weighted_798_mDice']*100:.2f} |"
        )

    lines.extend([
        "",
        "## 3. 前景 mIoU（%）与边界 Boundary F1（%，tol=2px）",
        "",
        "| 模型 | Kvasir IoU/BF1 | ClinicDB IoU/BF1 | ColonDB IoU/BF1 | CVC-300 IoU/BF1 | ETIS IoU/BF1 | 五库均值 IoU/BF1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, data in entries:
        b = data["best_val_test"]
        ds_map = b["datasets"]
        agg = b["aggregates"]
        lbl = f"**{MODEL_LABELS[name]}**" if name == "ramf_full" else MODEL_LABELS[name]
        cells = [
            f"{ds_map[ds]['mIoU']*100:.2f} / {ds_map[ds]['BF1']*100:.2f}"
            for ds in TEST_DATASETS
        ]
        lines.append(
            f"| {lbl} | " + " | ".join(cells)
            + f" | **{agg['mean5_mIoU']*100:.2f} / {agg['mean5_BF1']*100:.2f}** |"
        )

    lines.extend([
        "",
        "## 4. 补充对照：末轮（Epoch 50）五数据集 mDice（%）",
        "",
        "| 模型 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 跨库3均值 | 五库均值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, data in entries:
        b = data["last_epoch_test"]
        ds_map = b["datasets"]
        agg = b["aggregates"]
        lbl = f"**{MODEL_LABELS[name]}**" if name == "ramf_full" else MODEL_LABELS[name]
        lines.append(
            f"| {lbl} "
            f"| {ds_map['Kvasir']['mDice']*100:.2f} | {ds_map['CVC-ClinicDB']['mDice']*100:.2f} "
            f"| {ds_map['CVC-ColonDB']['mDice']*100:.2f} | {ds_map['CVC-300']['mDice']*100:.2f} "
            f"| {ds_map['ETIS-LaribPolypDB']['mDice']*100:.2f} "
            f"| {agg['unseen3_mDice']*100:.2f} | {agg['mean5_mDice']*100:.2f} |"
        )

    lines.extend([
        "",
        "## 5. 息肉面积分层对比（ColonDB & ETIS，最佳验证模型 mDice %）",
        "",
        "| 数据集 | 面积占比 | 样本数 | " + " | ".join(MODEL_LABELS[n] for n, _ in entries) + " |",
        "| --- | --- | ---: | " + " | ".join(["---:"] * len(entries)) + " |",
    ])
    for ds in ("CVC-ColonDB", "ETIS-LaribPolypDB"):
        for label, _, _ in SIZE_BINS:
            n_val = entries[0][1]["best_val_test"]["datasets"][ds]["by_size"][label]["n"]
            vals = []
            for _, data in entries:
                s = data["best_val_test"]["datasets"][ds]["by_size"][label]["mDice"]
                vals.append(f"{s*100:.2f}" if s is not None else "-")
            lines.append(f"| {ds} | {label} | {n_val} | " + " | ".join(vals) + " |")

    md_path = exp_root.parent / f"对比实验汇总报告_seed{seed}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated comparison report: {md_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(BASELINE_MODELS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--data-root", default=None)
    p.add_argument("--exp-root", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--skip-check", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    exp_root = Path(args.exp_root).resolve()
    train_script = Path(__file__).resolve().parent / "train_baselines.py"

    if not args.report_only:
        if not args.skip_check:
            run_unit_checks(exp_root)
        if args.check_only:
            return
        for name in args.models:
            status_path = exp_root / f"cmp_{name}_seed{args.seed}" / "status.json"
            if status_path.exists():
                st = json.loads(status_path.read_text(encoding="utf-8"))
                if st.get("state") == "completed":
                    print(f"[SKIP] cmp_{name}_seed{args.seed} already completed.", flush=True)
                    continue
            # Keep peak VRAM < 3.5 GB (leaving room for Windows WDDM ~1.6 GB on 6 GB RTX 3060)
            # while maintaining identical effective batch size = 8 across all models.
            if name == "unetpp" and args.batch_size == 8:
                bs, ga = 2, 4
            elif name in ("unet", "att_unet") and args.batch_size == 8:
                bs, ga = 4, 2
            else:
                bs, ga = args.batch_size, 1
            cmd = [
                sys.executable, "-u", str(train_script),
                "--model", name,
                "--seed", str(args.seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(bs),
                "--grad-accum", str(ga),
                "--exp-root", str(exp_root),
                "--resume",
            ]
            if args.data_root:
                cmd.extend(["--data-root", str(args.data_root)])
            print("Launching:", " ".join(cmd), flush=True)
            ret = subprocess.run(cmd)
            if ret.returncode != 0:
                raise SystemExit(f"Baseline {name} failed with code {ret.returncode}")
            generate_comparison_report(exp_root, args.seed)

    generate_comparison_report(exp_root, args.seed)


if __name__ == "__main__":
    main()
