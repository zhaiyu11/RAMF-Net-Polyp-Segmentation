"""Sequential ablation runner and report generator for Scheme A (RAMF-Net)."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from train import TEST_DATASETS, SIZE_BINS

DEFAULT_VARIANTS = ("baseline", "uniform_msf", "naive_asff", "ramf_full")
VARIANT_LABELS = {
    "baseline": "Baseline (PVTv2-B2 + FPN)",
    "uniform_msf": "+ 4-Scale Uniform Fusion",
    "naive_asff": "+ Naive Spatial ASFF",
    "ramf_rscaf": "+ RSCAF Only",
    "ramf_full": "RAMF-Net (RSCAF + UGFSF)",
}


def generate_report(exp_root: Path, variants: tuple[str, ...], seed: int) -> None:
    loaded = []
    for v in variants:
        p = exp_root / f"{v}_seed{seed}" / "test_results.json"
        if p.exists():
            loaded.append((v, json.loads(p.read_text(encoding="utf-8"))))
    if not loaded:
        print("No completed test_results.json found yet.", flush=True)
        return

    # Write summary.csv
    csv_path = exp_root / f"summary_seed{seed}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = [
            "variant", "best_epoch", "best_val_mDice", "params_total", "params_decoder",
            "train_min", "mean5_mDice", "unseen3_mDice", "mean5_mIoU", "mean5_BF1",
        ]
        for ds in TEST_DATASETS:
            cols.extend([f"{ds}_mDice", f"{ds}_mIoU", f"{ds}_BF1"])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for v, data in loaded:
            b = data["best_val_test"]
            agg = b["aggregates"]
            row = {
                "variant": v,
                "best_epoch": data["best_epoch"],
                "best_val_mDice": round(data["best_val_mDice"] * 100, 2),
                "params_total": data["params_total"],
                "params_decoder": data["params_decoder"],
                "train_min": round(data["total_train_sec"] / 60.0, 2),
                "mean5_mDice": round(agg["mean5_mDice"] * 100, 2),
                "unseen3_mDice": round(agg["unseen3_mDice"] * 100, 2),
                "mean5_mIoU": round(agg["mean5_mIoU"] * 100, 2),
                "mean5_BF1": round(agg["mean5_BF1"] * 100, 2),
            }
            for ds in TEST_DATASETS:
                d = b["datasets"][ds]
                row[f"{ds}_mDice"] = round(d["mDice"] * 100, 2)
                row[f"{ds}_mIoU"] = round(d["mIoU"] * 100, 2)
                row[f"{ds}_BF1"] = round(d["BF1"] * 100, 2)
            w.writerow(row)

    # Write Markdown report
    lines = [
        f"# 方案 A（RAMF-Net）本地五数据集消融实验报告（seed={seed}）",
        "",
        "## 1. 实验协议说明",
        "",
        "- **主干网络**：ImageNet-1k 预训练 `PVTv2-B2`（4 级金字塔特征，步长 4/8/16/32，统一投影至 64 通道）。",
        "- **数据划分**：基于 `TrainDataset`（Kvasir 900 + ClinicDB 550 = 1,450 张），按来源分层且对完全相同像素哈希分组后固定 90%/10% 划分（训练 1,305 / 验证 145）。",
        "- **选模与评估**：严格按验证集最高 `mDice` 选择检查点，训练结束后一次性在 5 个公开测试集原生分辨率评估（双线性插值 logits，`sigmoid >= 0.5`，无 min-max 归一化）。",
        "- **训练设置**：多尺度随机缩放 `[288, 352, 416]`，ImageNet 归一化，随机翻转/旋转/轻度亮度对比度抖动，四级深监督 `Structure Loss (wBCE + wIoU)`，AdamW (`lr=1e-4, wd=1e-4`) + CosineAnnealingLR + FP16 AMP。",
        "",
        "## 2. 主结果（最佳验证检查点，mDice %）",
        "",
        "| 配置 | 参数量 (解码器) | 最佳轮次 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 跨库3均值 | 五库均值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v, data in loaded:
        b = data["best_val_test"]
        ds_map = b["datasets"]
        agg = b["aggregates"]
        dec_k = data["params_decoder"] / 1e6
        tot_m = data["params_total"] / 1e6
        lines.append(
            f"| {VARIANT_LABELS.get(v, v)} | {tot_m:.2f}M ({dec_k:.2f}M) | {data['best_epoch']} "
            f"| {ds_map['Kvasir']['mDice']*100:.2f} | {ds_map['CVC-ClinicDB']['mDice']*100:.2f} "
            f"| {ds_map['CVC-ColonDB']['mDice']*100:.2f} | {ds_map['CVC-300']['mDice']*100:.2f} "
            f"| {ds_map['ETIS-LaribPolypDB']['mDice']*100:.2f} "
            f"| **{agg['unseen3_mDice']*100:.2f}** | **{agg['mean5_mDice']*100:.2f}** |"
        )

    lines.extend([
        "",
        "## 3. 前景 mIoU（%）与边界 Boundary F1（%，tol=2px）",
        "",
        "| 配置 | Kvasir IoU/BF1 | ClinicDB IoU/BF1 | ColonDB IoU/BF1 | CVC-300 IoU/BF1 | ETIS IoU/BF1 | 五库均值 IoU/BF1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for v, data in loaded:
        b = data["best_val_test"]
        ds_map = b["datasets"]
        agg = b["aggregates"]
        cells = [
            f"{ds_map[ds]['mIoU']*100:.2f} / {ds_map[ds]['BF1']*100:.2f}"
            for ds in TEST_DATASETS
        ]
        lines.append(
            f"| {VARIANT_LABELS.get(v, v)} | " + " | ".join(cells)
            + f" | **{agg['mean5_mIoU']*100:.2f} / {agg['mean5_BF1']*100:.2f}** |"
        )

    lines.extend([
        "",
        "## 4. 补充对照：末轮检查点五库均值（mDice %）",
        "",
        "| 配置 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 跨库3均值 | 五库均值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for v, data in loaded:
        b = data["last_epoch_test"]
        ds_map = b["datasets"]
        agg = b["aggregates"]
        lines.append(
            f"| {VARIANT_LABELS.get(v, v)} "
            f"| {ds_map['Kvasir']['mDice']*100:.2f} | {ds_map['CVC-ClinicDB']['mDice']*100:.2f} "
            f"| {ds_map['CVC-ColonDB']['mDice']*100:.2f} | {ds_map['CVC-300']['mDice']*100:.2f} "
            f"| {ds_map['ETIS-LaribPolypDB']['mDice']*100:.2f} "
            f"| {agg['unseen3_mDice']*100:.2f} | {agg['mean5_mDice']*100:.2f} |"
        )

    # Size-stratified mDice on ColonDB & ETIS (key small/large stress benchmarks)
    lines.extend([
        "",
        "## 5. 按息肉面积占比分层分析（ColonDB & ETIS，最佳验证模型 mDice %）",
        "",
        "| 数据集 | 面积占比 | 样本数 | " + " | ".join(VARIANT_LABELS.get(v, v) for v, _ in loaded) + " |",
        "| --- | --- | ---: | " + " | ".join(["---:"] * len(loaded)) + " |",
    ])
    for ds in ("CVC-ColonDB", "ETIS-LaribPolypDB"):
        for label, _, _ in SIZE_BINS:
            n_val = loaded[0][1]["best_val_test"]["datasets"][ds]["by_size"][label]["n"]
            vals = []
            for _, data in loaded:
                s = data["best_val_test"]["datasets"][ds]["by_size"][label]["mDice"]
                vals.append(f"{s*100:.2f}" if s is not None else "-")
            lines.append(f"| {ds} | {label} | {n_val} | " + " | ".join(vals) + " |")

    # Adaptive routing diagnostics for RAMF variants
    ramf_entries = [(v, d) for v, d in loaded if v in ("ramf_rscaf", "ramf_full")]
    if ramf_entries:
        lines.extend(["", "## 6. 自适应融合权重与门控诊断（RSCAF）", ""])
        for v, data in ramf_entries:
            lines.append(f"### {VARIANT_LABELS.get(v, v)}")
            lines.append("")
            lines.append("| 测试集 | Stage1 (1/4) γ / [s1,s2,s3,s4] | Stage2 (1/8) γ / 权重 | Stage3 (1/16) γ / 权重 | Stage4 (1/32) γ / 权重 |")
            lines.append("| --- | --- | --- | --- | --- |")
            diag = data["best_val_test"].get("diagnostics", {})
            for ds in TEST_DATASETS:
                dd = diag.get(ds, {})
                cells = []
                for s in ("stage1", "stage2", "stage3", "stage4"):
                    sd = dd.get(s, {})
                    g = sd.get("gamma", 0.0)
                    ws = sd.get("mean_scale_weights", [])
                    cells.append(f"γ={g:.2f}, {[round(x, 2) for x in ws]}")
                lines.append(f"| {ds} | " + " | ".join(cells) + " |")
            lines.append("")

    md_path = exp_root.parent / f"实验汇总报告_seed{seed}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated report: {md_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--data-root", default=None)
    p.add_argument("--exp-root", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    exp_root = Path(args.exp_root).resolve()
    train_script = Path(__file__).resolve().parent / "train.py"

    if not args.report_only:
        for variant in args.variants:
            status_path = exp_root / f"{variant}_seed{args.seed}" / "status.json"
            if status_path.exists():
                st = json.loads(status_path.read_text(encoding="utf-8"))
                if st.get("state") == "completed":
                    print(f"[SKIP] {variant}_seed{args.seed} already completed.", flush=True)
                    continue
            cmd = [
                sys.executable, "-u", str(train_script),
                "--variant", variant,
                "--seed", str(args.seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--exp-root", str(exp_root),
                "--resume",
            ]
            if args.data_root:
                cmd.extend(["--data-root", str(args.data_root)])
            print("Launching:", " ".join(cmd), flush=True)
            ret = subprocess.run(cmd)
            if ret.returncode != 0:
                raise SystemExit(f"Variant {variant} failed with code {ret.returncode}")
            # Update report after every completed variant so partial progress is always visible
            generate_report(exp_root, tuple(args.variants), args.seed)

    generate_report(exp_root, tuple(args.variants), args.seed)


if __name__ == "__main__":
    main()
