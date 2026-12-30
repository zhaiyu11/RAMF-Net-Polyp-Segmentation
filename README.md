# RAMF-Net: Residual Adaptive Multi-Scale Feature Fusion Network for Colonoscopic Polyp Segmentation

Official PyTorch implementation of **RAMF-Net** (*Residual Adaptive Multi-Scale Feature Fusion Network*), accompanied by controlled 3-seed ablation scripts, unified-protocol comparative baselines (`U-Net`, `Attention U-Net`, `UNet++`, `DeepLabV3+`), publication-grade figure generation scripts, and a bilingual (Chinese / English) real-time GPU web deployment workstation.

<p align="center">
  <img src="assets/fig_arch_ramf_overall_en.png" alt="RAMF-Net Overall Architecture" width="96%"/>
</p>

## Highlights

- **RSCAF (Residual Scale-Channel Adaptive Fusion)**: Decouples global scale-routing weights from channel-wise calibration and wraps the adaptive multi-scale aggregation inside a zero-initialized residual branch ($\gamma = 0$), avoiding the cross-domain instability observed in naive pixel-wise spatial ASFF.
- **UGFSF (Uncertainty-Guided Frequency-Spatial Fusion)**: Explicitly estimates pixel-wise boundary uncertainty $U(x) = 1 - 2|p(x) - 0.5|$ from coarse predictions and uses it to guide high-frequency residual extraction and fine-scale detail refinement.
- **Strict Unified Experimental Protocol**: Leakage-free SHA-256 content-grouped train/val split (`1,305` train / `145` val from Kvasir-SEG + CVC-ClinicDB), identical multi-scale training `[288, 352, 416]`, best-validation checkpoint selection, native-resolution evaluation across all 5 public polyp benchmarks (`798` test images) with fixed `sigmoid >= 0.5` thresholding (no per-image min-max normalization).
- **12/12 Paired-Seed Wins**: Across 3 independent random seeds (`8, 36, 42`; 15 ablation runs), RAMF-Net achieves **82.43% ± 0.41%** Unseen-3 mDice and **85.72% ± 0.14%** 5-dataset mean mDice, outperforming all 4 ablation variants on every single seed.
- **Bilingual Real-Time Web Workstation**: Standalone Python HTTP + PyTorch GPU deployment application supporting Chinese (`:8080`) and pure English (`:8081`) interfaces from a single GPU process (~45–52 ms / ~20 FPS on an RTX 3060 Laptop GPU), with live RSCAF scale-weight charts, boundary uncertainty maps, and side-by-side baseline comparison.

<p align="center">
  <img src="assets/fig_arch_ramf_modules_en.png" alt="RSCAF and UGFSF Module Architecture" width="96%"/>
</p>

---

## Repository Structure

```text
RAMF-Net-Polyp-Segmentation/
├── model.py                        # RAMF-Net (PVTv2-B2 + RSCAF + UGFSF) & all 5 ablation variants
├── baselines.py                    # 4 classic baselines: U-Net, Attention U-Net, UNet++, DeepLabV3+
├── train.py                        # Training, leak-free split loader, and native-res 5-dataset evaluator
├── train_baselines.py              # Unified-protocol trainer for the 4 comparative baselines
├── run_suite.py                    # Multi-variant ablation runner & report generator
├── run_comparisons.py              # Unit checks, sequential baseline training & comparison report
├── check_model.py                  # Forward/backward, grad, VRAM, and FPS verification for RAMF variants
├── generate_figures.py             # Main paper figures (qualitative, ablation, size-stratified, RSCAF weights)
├── generate_extra_figures_en.py    # Extended analysis figures (dataset distribution, UGFSF, Pareto trade-off)
├── draw_ramf_architecture.py       # Publication-grade RAMF-Net & RSCAF/UGFSF architecture diagrams
├── draw_system_arch_en.py          # Web deployment workstation system architecture diagram
├── web_app/
│   ├── server.py                   # Bilingual (ZH + EN) real-time GPU inference & XAI web workstation
│   └── server_en.py                # Standalone English-edition launcher
├── splits/
│   └── split_seed42.json           # Portable relative-path 1,305 / 145 leak-free train/val split
├── results/                        # Verified CSV/JSON experiment summaries (3-seed ablation & 5-model cmp)
├── assets/                         # 300-DPI English figures for documentation & thesis reference
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quantitative Results

### 1. Three-Seed Controlled Ablation Study (`seeds = 8, 36, 42`, `mean ± std %`)

Full records are archived in [`results/multiseed_summary.csv`](results/multiseed_summary.csv).

| Variant | Params | Kvasir | ClinicDB | ColonDB (Unseen) | CVC-300 (Unseen) | ETIS (Unseen) | **Unseen-3 mDice** | **5-Dataset mDice** | mIoU | BF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (PVTv2-B2 + FPN) | 25.08M | 92.03 ± 0.11 | 90.11 ± 1.25 | 77.38 ± 0.69 | 85.80 ± 0.20 | 75.73 ± 0.09 | 79.64 ± 0.19 | 84.21 ± 0.32 | 77.53 ± 0.53 | 52.78 ± 1.21 |
| + Uniform MSF | 25.31M | 91.59 ± 0.27 | 90.13 ± 0.72 | 78.73 ± 0.37 | 86.78 ± 0.69 | 78.47 ± 1.27 | 81.33 ± 0.30 | 85.14 ± 0.17 | 78.49 ± 0.22 | 52.81 ± 0.42 |
| + Naive Spatial ASFF | 25.32M | 91.61 ± 0.32 | 90.47 ± 0.56 | 77.81 ± 2.24 | 86.44 ± 1.11 | 78.60 ± 1.19 | 80.95 ± 1.32 | 84.99 ± 0.70 | 78.34 ± 0.69 | 52.72 ± 0.41 |
| + RSCAF Only | 25.41M | 91.37 ± 0.59 | 89.73 ± 0.42 | 78.90 ± 0.87 | 87.31 ± 0.42 | 78.00 ± 1.66 | 81.40 ± 0.83 | 85.06 ± 0.45 | 78.32 ± 0.54 | 53.14 ± 1.40 |
| **RAMF-Net (RSCAF + UGFSF)** | **25.65M** | 91.11 ± 0.91 | 90.19 ± 0.33 | **79.00 ± 0.96** | **88.73 ± 1.14** | **79.56 ± 0.84** | **82.43 ± 0.41** | **85.72 ± 0.14** | **79.27 ± 0.29** | **54.14 ± 0.90** |

### 2. Unified-Protocol Comparative Benchmark (`seed = 42`, native resolution, `sigmoid >= 0.5`)

Full records are archived in [`results/comparison_summary_seed42.csv`](results/comparison_summary_seed42.csv).

| Model | Params | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | **Unseen-3 mDice** | **5-Dataset mDice** | mIoU | BF1 | FPS (352, AMP) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net (Original) | 31.04M | 85.03 | 83.46 | 62.66 | 75.93 | 45.34 | 61.31 | 70.48 | 62.75 | 40.14 | 33.8 |
| Attention U-Net (Original) | 34.87M | 85.46 | 84.35 | 63.06 | 76.26 | 48.90 | 62.74 | 71.60 | 64.33 | 42.32 | 37.1 |
| UNet++ (Original) | 9.16M | 83.24 | 80.23 | 59.89 | 74.00 | 42.98 | 58.96 | 68.07 | 60.64 | 39.34 | 39.9 |
| DeepLabV3+ (ResNet-50, OS=16) | 40.35M | 89.24 | 89.94 | 71.36 | 80.93 | 55.34 | 69.21 | 77.36 | 71.37 | 48.83 | 72.2 |
| **RAMF-Net (Ours)** | **25.65M** | **92.16** | **90.41** | **79.20** | **87.56** | **79.18** | **81.98** | **85.70** | **79.31** | **53.42** | **20.9** |

<p align="center">
  <img src="assets/fig1_qualitative_comparison.png" alt="Qualitative Comparison across 5 Benchmarks" width="96%"/>
</p>

<p align="center">
  <img src="assets/fig4_rscaf_scale_weights.png" alt="RSCAF Adaptive Scale Routing Weights" width="90%"/>
</p>

---

## Setup & Dataset Preparation

### 1. Environment

```bash
conda create -n ramf python=3.9 -y
conda activate ramf
# Install PyTorch matching your CUDA toolkit, e.g. CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Dataset Layout (PraNet Standard 5-Benchmark Protocol)

Download the standard PraNet polyp segmentation dataset bundle (`TrainDataset` + `TestDataset`) and organize it under `./data` (or pass `--data-root /path/to/data` or set `RAMF_DATA_ROOT`):

```text
data/
├── TrainDataset/
│   ├── image/              # 1,450 images (900 Kvasir-SEG + 550 CVC-ClinicDB)
│   └── masks/
└── TestDataset/
    ├── Kvasir/             # images/ & masks/ (100)
    ├── CVC-ClinicDB/       # images/ & masks/ (62)
    ├── CVC-ColonDB/        # images/ & masks/ (380)
    ├── CVC-300/            # images/ & masks/ (60)
    └── ETIS-LaribPolypDB/  # images/ & masks/ (196)
```

> Note: On first training run, `train.py` automatically loads the portable relative-path split [`splits/split_seed42.json`](splits/split_seed42.json) (`1,305` train / `145` val, content-grouped by SHA-256 to prevent duplicate leakage).

---

## Quick Start

### 1. Model Sanity Check (Shapes, Gradients, Peak VRAM, FPS)

```bash
python check_model.py
```

### 2. Train RAMF-Net (Single Run)

```bash
python train.py \
  --variant ramf_full \
  --data-root ./data \
  --exp-root ./runs \
  --seed 42 \
  --epochs 50 \
  --batch-size 8
```

Supported `--variant` values: `baseline`, `uniform_msf`, `naive_asff`, `ramf_rscaf`, `ramf_full`.

### 3. Run Full 5-Variant Ablation Suite

```bash
python run_suite.py --data-root ./data --exp-root ./runs --seed 42 --epochs 50
```

### 4. Train All 4 Comparative Baselines under the Same Protocol

```bash
python run_comparisons.py --data-root ./data --exp-root ./runs --seed 42 --epochs 50
```

### 5. Launch the Bilingual Real-Time Web Workstation

Once `runs/ramf_full_seed42/best.pt` (and optionally comparison baseline checkpoints) are available:

```bash
# Serve Chinese UI on :8080 and pure English UI on :8081 from a single GPU process
python web_app/server.py --host 127.0.0.1 --port 8080 --en-port 8081 --runs-dir ./runs --data-root ./data

# Or launch the standalone English edition only
python web_app/server_en.py --host 127.0.0.1 --port 8081 --runs-dir ./runs --data-root ./data
```

<p align="center">
  <img src="assets/fig9_web_system_arch_en.png" alt="Web Deployment System Architecture" width="96%"/>
</p>

---

## Citation

If you find this codebase or experimental protocol helpful in your research, please consider citing:

```bibtex
@misc{ramfnet2026polyp,
  title  = {RAMF-Net: Residual Adaptive Multi-Scale Feature Fusion Network for Colonoscopic Polyp Segmentation},
  author = {RAMF-Net Authors},
  year   = {2026},
  howpublished = {\url{https://github.com/zhaiyu11/RAMF-Net-Polyp-Segmentation}}
}
```

## License

This project is released under the [MIT License](LICENSE).
