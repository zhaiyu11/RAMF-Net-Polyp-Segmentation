"""RAMF-Net Colonoscopic Polyp Segmentation Web Deployment Application.

Clinical-style local web workstation for real-time GPU inference, interpretability
visualization (RSCAF scale weights + boundary uncertainty map), side-by-side baseline
comparison, single/batch upload, and one-click 5-dataset defense demo samples.

Run:
    python web_app/server.py --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

_EXTRA_DEPS = os.environ.get("RAMF_EXTRA_DEPS", "")
if _EXTRA_DEPS and Path(_EXTRA_DEPS).exists() and _EXTRA_DEPS not in sys.path:
    sys.path.insert(0, _EXTRA_DEPS)
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label as cc_label
import torch
import torch.nn.functional as F

from baselines import build_baseline
from model import RAMFPolypNet
from train import DEFAULT_DATA_ROOT, collect_pairs, compute_image_metrics, pil_to_tensor_norm

RUNS_DIR = Path(os.environ.get("RAMF_RUNS_DIR", str(EXP_DIR / "runs")))
DATA_ROOT = DEFAULT_DATA_ROOT
INFER_LOCK = threading.Lock()
HISTORY_LOGS: Dict[str, List[Dict[str, Any]]] = {"zh": [], "en": []}
MAX_HISTORY = 20


class ModelManager:
    """Manages GPU-loaded RAMF-Net and lazy-loaded optional comparison models."""

    def __init__(self, input_size: int = 352):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = input_size
        self.models: Dict[str, torch.nn.Module] = {}
        self.params: Dict[str, int] = {}
        self.warmup_ms: float = 0.0

        self._load_ramf()

    def _load_ramf(self) -> None:
        ckpt = RUNS_DIR / "ramf_full_seed42" / "best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"RAMF-Net checkpoint not found: {ckpt}")
        m = RAMFPolypNet("ramf_full", channels=64, pretrained=False).to(self.device)
        state = torch.load(ckpt, map_location=self.device, weights_only=False)
        m.load_state_dict(state["model"])
        m.eval()
        self.models["ramf_full"] = m
        self.params["ramf_full"] = sum(p.numel() for p in m.parameters())

        # Warmup GPU for accurate inference latency measurements
        dummy = torch.randn(1, 3, self.input_size, self.input_size, device=self.device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            for _ in range(3):
                _ = m(dummy)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = m(dummy)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def get_model(self, name: str) -> torch.nn.Module:
        if name in self.models:
            return self.models[name]
        ckpt_map = {
            "deeplabv3p": RUNS_DIR / "cmp_deeplabv3p_seed42" / "best.pt",
            "unet": RUNS_DIR / "cmp_unet_seed42" / "best.pt",
            "att_unet": RUNS_DIR / "cmp_att_unet_seed42" / "best.pt",
            "unetpp": RUNS_DIR / "cmp_unetpp_seed42" / "best.pt",
            "naive_asff": RUNS_DIR / "naive_asff_seed42" / "best.pt",
        }
        if name not in ckpt_map or not ckpt_map[name].exists():
            raise ValueError(f"Comparison model unavailable: {name}")
        if name == "naive_asff":
            m = RAMFPolypNet("naive_asff", channels=64, pretrained=False).to(self.device)
        else:
            m = build_baseline(name, pretrained=False).to(self.device)
        state = torch.load(ckpt_map[name], map_location=self.device, weights_only=False)
        m.load_state_dict(state["model"])
        m.eval()
        self.models[name] = m
        self.params[name] = sum(p.numel() for p in m.parameters())
        return m

    @torch.no_grad()
    def predict(
        self,
        pil_rgb: Image.Image,
        model_name: str = "ramf_full",
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        w_orig, h_orig = pil_rgb.size
        resized = pil_rgb.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        x = pil_to_tensor_norm(resized).unsqueeze(0).to(self.device)

        with INFER_LOCK:
            model = self.get_model(model_name)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                if model_name == "ramf_full":
                    outs, diags = model(x, return_diag=True)
                else:
                    outs, diags = model(x), {}
            logits = outs[0].float()
            prob_t = torch.sigmoid(
                F.interpolate(logits, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
            )[0, 0]
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

        prob = prob_t.cpu().numpy().astype(np.float32)
        diag_out: Dict[str, Any] = {}
        if diags:
            for sname, d in diags.items():
                diag_out[sname] = {
                    "gamma": round(float(d["gamma"].item()), 4) if "gamma" in d else None,
                    "weights": [round(float(v), 4) for v in d["scale_weights"][0].cpu().numpy()],
                }
        return prob, round(latency_ms, 2), diag_out


def encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def apply_colormap_jet(arr01: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy turbo/jet-like heatmap (0..1 -> RGB uint8)."""
    v = np.clip(arr01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def apply_colormap_amber(arr01: np.ndarray) -> np.ndarray:
    """Clean dark-to-gold-to-white colormap for boundary uncertainty U in [0, 1]."""
    v = np.clip(arr01, 0.0, 1.0)
    r = np.clip(v * 1.9, 0.0, 1.0)
    g = np.clip((v - 0.25) * 1.45, 0.0, 1.0)
    b = np.clip((v - 0.65) * 2.5, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def render_overlay(rgb_arr: np.ndarray, mask_bin: np.ndarray, gt_bin: Optional[np.ndarray] = None) -> Image.Image:
    """Blend semi-transparent emerald mask + bright yellow contour (+ cyan GT contour if provided)."""
    out = rgb_arr.astype(np.float32).copy()
    m = mask_bin.astype(bool)
    # Soft emerald-teal fill
    out[m] = out[m] * 0.58 + np.array([16.0, 200.0, 130.0], dtype=np.float32) * 0.42
    # Crisp 2-pixel yellow predicted contour
    contour = binary_dilation(m, iterations=2) ^ binary_erosion(m, iterations=1)
    out[contour] = np.array([255.0, 230.0, 40.0], dtype=np.float32)
    # Optional cyan ground-truth contour for benchmark demo verification
    if gt_bin is not None:
        g = gt_bin.astype(bool)
        g_cnt = binary_dilation(g, iterations=1) ^ binary_erosion(g, iterations=1)
        out[g_cnt] = np.array([56.0, 189.0, 248.0], dtype=np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def analyze_prediction(
    rgb_img: Image.Image,
    prob: np.ndarray,
    threshold: float,
    gt_bin: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    rgb_arr = np.asarray(rgb_img)
    mask_bin = (prob >= threshold).astype(np.uint8)
    uncertainty = 1.0 - 2.0 * np.abs(prob - 0.5)

    # Connected component & bounding-box stats
    labeled, n_raw = cc_label(mask_bin)
    # Filter tiny 1-3px dust speckles only for clinical region count (keep raw mask untouched for metrics!)
    lesions = []
    h, w = mask_bin.shape
    for cid in range(1, n_raw + 1):
        ys, xs = np.where(labeled == cid)
        area_px = int(len(ys))
        if area_px < 10:
            continue
        lesions.append({
            "area_px": area_px,
            "area_pct": round(area_px * 100.0 / (h * w), 2),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "mean_conf": round(float(prob[ys, xs].mean()) * 100.0, 1),
        })
    lesions.sort(key=lambda d: d["area_px"], reverse=True)

    fg_pixels = int(mask_bin.sum())
    area_pct = round(fg_pixels * 100.0 / (h * w), 2)
    mean_conf = round(float(prob[mask_bin == 1].mean()) * 100.0, 1) if fg_pixels > 0 else 0.0
    max_conf = round(float(prob.max()) * 100.0, 1)

    # Downscale very large images only for lightweight JSON preview transport if needed
    max_side = 560
    scale = min(1.0, max_side / max(h, w))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    def prep(im: Image.Image, nearest: bool = False) -> str:
        if scale < 1.0:
            im = im.resize((pw, ph), Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
        return encode_png_b64(im)

    overlay_img = render_overlay(rgb_arr, mask_bin, gt_bin=gt_bin)
    mask_img = Image.fromarray((mask_bin * 255).astype(np.uint8))
    prob_img = Image.fromarray(apply_colormap_jet(prob))
    unc_img = Image.fromarray(apply_colormap_amber(uncertainty))

    gt_metrics = None
    if gt_bin is not None:
        m = compute_image_metrics(mask_bin, gt_bin, compute_bf1=True)
        gt_metrics = {
            "dice": round(m["dice"] * 100.0, 2),
            "iou": round(m["iou"] * 100.0, 2),
            "bf1": round(m["bf1"] * 100.0, 2),
            "precision": round(m["precision"] * 100.0, 2),
            "recall": round(m["recall"] * 100.0, 2),
        }

    return {
        "image_size": [w, h],
        "polyp_detected": len(lesions) > 0,
        "lesion_count": len(lesions),
        "lesions": lesions[:5],
        "area_pct": area_pct,
        "mean_conf_pct": mean_conf,
        "max_conf_pct": max_conf,
        "gt_metrics": gt_metrics,
        "images": {
            "original": prep(rgb_img),
            "overlay": prep(overlay_img),
            "mask": prep(mask_img, nearest=True),
            "prob_map": prep(prob_img),
            "uncertainty_map": prep(unc_img),
        },
    }


def discover_demo_samples(data_root: Optional[Path] = None) -> List[Dict[str, str]]:
    """Select curated built-in samples across all 5 benchmarks for one-click defense demos."""
    samples = []
    specs = [
        ("Kvasir", "Kvasir-SEG（同域标准）", "Kvasir-SEG (Seen Standard)", [0, 5]),
        ("CVC-ClinicDB", "CVC-ClinicDB（同域视频帧）", "CVC-ClinicDB (Seen Video)", [2, 10]),
        ("CVC-ColonDB", "CVC-ColonDB（跨中心）", "CVC-ColonDB (Unseen Center)", [12, 45]),
        ("CVC-300", "CVC-300（跨中心）", "CVC-300 (Unseen Center)", [4, 18]),
        ("ETIS-LaribPolypDB", "ETIS-Larib（高难小息肉）", "ETIS-Larib (Unseen Tiny)", [3, 25]),
    ]
    test_root = (data_root or DATA_ROOT) / "TestDataset"
    if not test_root.exists():
        return samples
    for ds_name, cn_label, en_label, indices in specs:
        ds_dir = test_root / ds_name
        if not ds_dir.exists():
            continue
        pairs = collect_pairs(ds_dir / "images", ds_dir / "masks")
        for idx in indices:
            if idx < len(pairs):
                key, ip, mp = pairs[idx]
                samples.append({
                    "id": f"{ds_name}::{key}",
                    "dataset": ds_name,
                    "label_zh": f"{cn_label} · #{key}",
                    "label_en": f"{en_label} · #{key}",
                    "image_path": ip,
                    "mask_path": mp,
                })
    return samples


DEMO_SAMPLES = discover_demo_samples()
DEMO_MAP = {s["id"]: s for s in DEMO_SAMPLES}
MANAGER: Optional[ModelManager] = None


UI_TEXT: Dict[str, Dict[str, str]] = {
    "zh": {
        "html_lang": "zh-CN",
        "page_title": "RAMF-Net 结肠镜息肉智能辅助分割系统",
        "header_title": "RAMF-Net 结肠镜息肉智能辅助分割工作站",
        "header_sub": "基于残差式自适应多尺度特征融合（RSCAF + UGFSF）的实时推理与可解释性部署端",
        "dev_loading": "模型加载中...",
        "param_init": "参数: -",
        "lat_init": "预热延迟: -",
        "sec1_title": "1. 图像输入与参数配置",
        "drop_title": "点击或拖拽上传结肠镜图像",
        "drop_sub": "支持 PNG / JPG / BMP（支持多图批量评估）",
        "thr_label": "分割二值化阈值",
        "cmp_label": "同屏对比基线模型（可选）",
        "cmp_none": "不开启对比（仅 RAMF-Net）",
        "cmp_deeplab": "DeepLabV3+ (ResNet-50 原版)",
        "cmp_unet": "U-Net (Original 原版)",
        "cmp_att": "Attention U-Net (Original 原版)",
        "cmp_unetpp": "UNet++ (Original 原版)",
        "cmp_asff": "Naive ASFF (PVTv2-B2 消融对照)",
        "run_btn": "执行智能分割推理",
        "sec2_title": "2. 五库内置典型病例（一键演示）",
        "loading_samples": "加载内置样本...",
        "sec3_title": "3. 近期推理记录",
        "no_history": "暂无推理记录",
        "disclaimer_strong": "科研与临床合规提示：",
        "disclaimer_body": "本系统为硕士学位论文《基于自适应多尺度特征融合的结肠镜息肉图像分割方法研究》的原型部署验证平台，输出结果仅供科研演示与辅助参考，不作为独立临床诊断依据。",
        "kpi_title": "实时定量分析摘要",
        "case_placeholder": "请选择内置病例或上传结肠镜图像",
        "spinner": "⏳ GPU 推理中...",
        "kpi_detect": "息肉检出状态",
        "kpi_count": "检出病灶区域数",
        "kpi_area": "息肉面积占比",
        "kpi_conf": "前景平均置信度",
        "kpi_lat": "单帧推理耗时 / FPS",
        "kpi_gt": "真值核验 Dice / IoU / BF1",
        "vis_title": "多视图可视化结果",
        "vis_legend": "（黄线：RAMF-Net 预测轮廓；青线：真值标注轮廓）",
        "dl_overlay": "下载叠加图",
        "dl_mask": "下载二值掩膜",
        "tile_orig": "原始内镜图像",
        "tile_overlay": "息肉分割叠加与轮廓",
        "tile_overlay_sub": "Threshold Overlay",
        "tile_prob": "前景概率热力图 P₁",
        "tile_unc": "边界不确定性图 U",
        "cmp_card_title": "同屏对比视图（RAMF-Net vs ",
        "cmp_card_end": "）",
        "batch_title": "批量推理汇总结果",
        "export_csv": "导出 CSV 报告",
        "th_file": "文件名",
        "th_size": "尺寸",
        "th_lesions": "病灶数",
        "th_area": "面积占比(%)",
        "th_conf": "平均置信度(%)",
        "th_lat": "耗时(ms)",
        "rscaf_title": "RSCAF 在线自适应多尺度权重可视化",
        "rscaf_sub": "（当前输入图像在 Stage 1–4 实时学到的 E1–E4 融合权重 α）",
        "js_warmup_prefix": "单帧预热: ",
        "js_no_samples": "未检测到内置测试集",
        "js_infer_err": "推理失败: ",
        "js_req_err": "请求异常: ",
        "js_case_prefix": "当前病例：",
        "js_detected": "检出息肉",
        "js_not_detected": "未检出",
        "js_count_unit": " 处",
        "js_area_prefix": "面积 ",
        "js_uniform_lbl": "等权基准 0.25",
    },
    "en": {
        "html_lang": "en",
        "page_title": "RAMF-Net Colonoscopic Polyp Segmentation Workstation",
        "header_title": "RAMF-Net Colonoscopic Polyp Segmentation Workstation",
        "header_sub": "Real-Time GPU Inference & Interpretability Deployment via Residual Adaptive Multi-Scale Feature Fusion (RSCAF + UGFSF)",
        "dev_loading": "Loading model...",
        "param_init": "Params: -",
        "lat_init": "Warmup: -",
        "sec1_title": "1. Image Input & Inference Settings",
        "drop_title": "Click or Drag Colonoscopic Image Here",
        "drop_sub": "Supports PNG / JPG / BMP (Single or Batch Screening)",
        "thr_label": "Binarization Threshold",
        "cmp_label": "Side-by-Side Baseline Comparison (Optional)",
        "cmp_none": "Disabled (RAMF-Net Only)",
        "cmp_deeplab": "DeepLabV3+ (ResNet-50, Original)",
        "cmp_unet": "U-Net (Original)",
        "cmp_att": "Attention U-Net (Original)",
        "cmp_unetpp": "UNet++ (Original)",
        "cmp_asff": "Naive ASFF (PVTv2-B2 Ablation)",
        "run_btn": "Run Polyp Segmentation",
        "sec2_title": "2. Built-in 5-Benchmark Demo Cases",
        "loading_samples": "Loading demo samples...",
        "sec3_title": "3. Recent Inference Log",
        "no_history": "No inference records yet",
        "disclaimer_strong": "Research & Clinical Notice: ",
        "disclaimer_body": "This workstation is a prototype deployment platform for the Master's thesis \"Research on Colonoscopic Polyp Image Segmentation Based on Adaptive Multi-Scale Feature Fusion\". Outputs are for academic demonstration and decision support only, not standalone clinical diagnosis.",
        "kpi_title": "Real-Time Quantitative Summary",
        "case_placeholder": "Select a demo case or upload a colonoscopic image",
        "spinner": "⏳ Running GPU Inference...",
        "kpi_detect": "Detection Status",
        "kpi_count": "Detected Regions",
        "kpi_area": "Polyp Area Ratio",
        "kpi_conf": "Mean Foreground Conf.",
        "kpi_lat": "Latency / Throughput",
        "kpi_gt": "GT Verification (Dice / IoU / BF1)",
        "vis_title": "Multi-View Clinical Visualization",
        "vis_legend": "(Yellow: RAMF-Net Contour; Cyan: Ground-Truth Contour)",
        "dl_overlay": "Download Overlay",
        "dl_mask": "Download Binary Mask",
        "tile_orig": "Original Endoscopic Image",
        "tile_overlay": "Segmentation Overlay & Contour",
        "tile_overlay_sub": "Threshold Overlay",
        "tile_prob": "Foreground Probability Map P₁",
        "tile_unc": "Boundary Uncertainty Map U",
        "cmp_card_title": "Side-by-Side Comparison (RAMF-Net vs ",
        "cmp_card_end": ")",
        "batch_title": "Batch Screening Summary",
        "export_csv": "Export CSV Report",
        "th_file": "Filename",
        "th_size": "Resolution",
        "th_lesions": "Regions",
        "th_area": "Area (%)",
        "th_conf": "Mean Conf. (%)",
        "th_lat": "Latency (ms)",
        "rscaf_title": "Online RSCAF Adaptive Multi-Scale Fusion Weights",
        "rscaf_sub": "(Input-Conditioned E1–E4 Fusion Weights α Across Stages 1–4)",
        "js_warmup_prefix": "Warmup: ",
        "js_no_samples": "No built-in benchmark dataset found",
        "js_infer_err": "Inference failed: ",
        "js_req_err": "Request error: ",
        "js_case_prefix": "Active Case: ",
        "js_detected": "Polyp Detected",
        "js_not_detected": "No Polyp",
        "js_count_unit": "",
        "js_area_prefix": "Area ",
        "js_uniform_lbl": "Uniform Prior 0.25",
    },
}


APP_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="__HTML_LANG__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #f4f7fb; --card: #ffffff; --border: #dce4ef; --text: #162133; --muted: #5c6c84;
    --primary: #1a66cc; --primary-soft: #eaf2ff; --ok: #138a52; --warn: #d97706; --err: #c9302c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }
  header { background: linear-gradient(120deg, #0f294a, #194b85); color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; box-shadow: 0 2px 10px rgba(15,41,74,.18); }
  header h1 { margin: 0; font-size: 18px; letter-spacing: .3px; }
  .h-sub { font-size: 12px; opacity: .84; margin-top: 2px; }
  .pill { background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.28); border-radius: 999px; padding: 4px 11px; font-size: 12px; color: #fff; text-decoration: none; }
  .pill.lang-link { cursor: pointer; font-weight: 600; background: rgba(255,255,255,.22); }
  .pill.lang-link:hover { background: rgba(255,255,255,.35); }
  .layout { max-width: 1480px; margin: 18px auto 36px; padding: 0 20px; display: grid; grid-template-columns: 335px 1fr; gap: 18px; align-items: start; }
  @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; box-shadow: 0 2px 8px rgba(15,35,65,.04); }
  .card h2 { margin: 0 0 12px; font-size: 14.5px; color: #0f294a; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .stack { display: grid; gap: 16px; }
  .dropzone { border: 2px dashed #9cb5d8; border-radius: 10px; padding: 20px 14px; text-align: center; background: #f8fbff; cursor: pointer; transition: all .2s; }
  .dropzone:hover, .dropzone.drag { border-color: var(--primary); background: var(--primary-soft); }
  .dropzone strong { display: block; font-size: 14px; color: var(--primary); margin-bottom: 4px; }
  .sub { font-size: 12px; color: var(--muted); }
  .ctrl-row { margin-top: 12px; display: grid; gap: 8px; }
  label.fld { font-size: 12.5px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  select, input[type=range] { width: 100%; }
  select { padding: 7px 9px; border: 1px solid var(--border); border-radius: 7px; background: #fff; font-size: 13px; color: var(--text); }
  .btn { width: 100%; padding: 9px 14px; border-radius: 8px; border: none; font-size: 13.5px; font-weight: 600; cursor: pointer; transition: .15s; }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-primary:hover { background: #1453a8; }
  .btn-primary:disabled { background: #9db7dc; cursor: not-allowed; }
  .btn-ghost { background: #eef3fa; color: #1d3a63; border: 1px solid #d0dceb; width: auto; padding: 5px 10px; font-size: 12px; }
  .btn-ghost:hover { background: #e0eaf8; }
  .sample-list { display: grid; gap: 6px; max-height: 255px; overflow-y: auto; }
  .sample-btn { text-align: left; padding: 7px 10px; border-radius: 7px; border: 1px solid var(--border); background: #fafcff; font-size: 12.2px; cursor: pointer; color: var(--text); }
  .sample-btn:hover { border-color: var(--primary); background: var(--primary-soft); }
  .sample-btn.active { border-color: var(--primary); background: #dbeaff; font-weight: 600; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
  .kpi-box { background: #f8fbff; border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
  .kpi-lbl { font-size: 11.5px; color: var(--muted); }
  .kpi-val { font-size: 20px; font-weight: 700; margin-top: 3px; color: #0f294a; }
  .vis-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
  .vis-tile { border: 1px solid var(--border); border-radius: 9px; overflow: hidden; background: #0f172a; }
  .vis-tile img { width: 100%; height: 220px; object-fit: contain; display: block; background: #0b1120; }
  .vis-cap { background: #fff; padding: 7px 10px; font-size: 12px; display: flex; justify-content: space-between; align-items: center; border-top: 1px solid var(--border); }
  .cmp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 720px) { .cmp-grid { grid-template-columns: 1fr; } }
  svg { width: 100%; height: 210px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.3px; }
  th, td { padding: 6px 8px; border-bottom: 1px solid #edf1f7; text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .disclaimer { background: #fff8eb; border: 1px solid #f4d398; color: #7c4a03; border-radius: 8px; padding: 9px 12px; font-size: 12px; line-height: 1.5; }
  .spinner { display: none; font-size: 12.5px; color: var(--primary); font-weight: 600; }
  .spinner.on { display: inline-block; }
</style>
</head>
<body>
<header>
  <div>
    <h1>__HEADER_TITLE__</h1>
    <div class="h-sub">__HEADER_SUB__</div>
  </div>
  <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
    <span class="pill" id="devBadge">__DEV_LOADING__</span>
    <span class="pill" id="paramBadge">__PARAM_INIT__</span>
    <span class="pill" id="latBadge">__LAT_INIT__</span>
    <a class="pill lang-link" href="__SWITCH_HREF__" title="Switch Language">__SWITCH_LABEL__</a>
  </div>
</header>

<div class="layout">
  <aside class="stack">
    <div class="card">
      <h2>__SEC1_TITLE__</h2>
      <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
        <strong>__DROP_TITLE__</strong>
        <span class="sub">__DROP_SUB__</span>
      </div>
      <input type="file" id="fileInput" accept="image/*" multiple style="display:none">

      <div class="ctrl-row">
        <label class="fld">
          <span>__THR_LABEL__</span>
          <strong id="thrVal">0.50</strong>
        </label>
        <input type="range" id="thrSlider" min="0.10" max="0.90" step="0.05" value="0.50"
               oninput="document.getElementById('thrVal').textContent=parseFloat(this.value).toFixed(2)">

        <label class="fld" style="margin-top:4px;"><span>__CMP_LABEL__</span></label>
        <select id="cmpSelect">
          <option value="">__CMP_NONE__</option>
          <option value="deeplabv3p">__CMP_DEEPLAB__</option>
          <option value="unet">__CMP_UNET__</option>
          <option value="att_unet">__CMP_ATT__</option>
          <option value="unetpp">__CMP_UNETPP__</option>
          <option value="naive_asff">__CMP_ASFF__</option>
        </select>

        <button class="btn btn-primary" id="runBtn" onclick="rerunCurrent()" style="margin-top:6px;">__RUN_BTN__</button>
      </div>
    </div>

    <div class="card">
      <h2>__SEC2_TITLE__</h2>
      <div class="sample-list" id="sampleList">__LOADING_SAMPLES__</div>
    </div>

    <div class="card">
      <h2>__SEC3_TITLE__</h2>
      <div id="histBox" class="sub">__NO_HISTORY__</div>
    </div>

    <div class="disclaimer">
      <strong>__DISCLAIMER_STRONG__</strong>__DISCLAIMER_BODY__
    </div>
  </aside>

  <section class="stack">
    <div class="card">
      <h2>
        <span>__KPI_TITLE__ <span id="caseTitle" class="sub" style="margin-left:8px;font-weight:400;">__CASE_PLACEHOLDER__</span></span>
        <span class="spinner" id="spin">__SPINNER__</span>
      </h2>
      <div class="kpis" id="kpiRow">
        <div class="kpi-box"><div class="kpi-lbl">__KPI_DETECT__</div><div class="kpi-val" id="kDetect">-</div></div>
        <div class="kpi-box"><div class="kpi-lbl">__KPI_COUNT__</div><div class="kpi-val" id="kCount">-</div></div>
        <div class="kpi-box"><div class="kpi-lbl">__KPI_AREA__</div><div class="kpi-val" id="kArea">-</div></div>
        <div class="kpi-box"><div class="kpi-lbl">__KPI_CONF__</div><div class="kpi-val" id="kConf">-</div></div>
        <div class="kpi-box"><div class="kpi-lbl">__KPI_LAT__</div><div class="kpi-val" id="kLat">-</div></div>
        <div class="kpi-box" id="kGtBox" style="display:none;"><div class="kpi-lbl">__KPI_GT__</div><div class="kpi-val" id="kGt" style="font-size:15.5px;color:#138a52;">-</div></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>__VIS_TITLE__ <span class="sub" style="font-weight:400;">__VIS_LEGEND__</span></span>
        <div style="display:flex;gap:8px;">
          <button class="btn btn-ghost" onclick="downloadImg('imgOverlay','ramf_overlay.png')">__DL_OVERLAY__</button>
          <button class="btn btn-ghost" onclick="downloadImg('imgMask','ramf_mask.png')">__DL_MASK__</button>
        </div>
      </h2>
      <div class="vis-grid">
        <div class="vis-tile"><img id="imgOrig" alt="Original"><div class="vis-cap"><strong>__TILE_ORIG__</strong><span class="sub" id="szLbl">-</span></div></div>
        <div class="vis-tile"><img id="imgOverlay" alt="Overlay"><div class="vis-cap"><strong>__TILE_OVERLAY__</strong><span class="sub">__TILE_OVERLAY_SUB__</span></div></div>
        <div class="vis-tile"><img id="imgProb" alt="Probability"><div class="vis-cap"><strong>__TILE_PROB__</strong><span class="sub">0.0 → 1.0</span></div></div>
        <div class="vis-tile"><img id="imgUnc" alt="Uncertainty"><div class="vis-cap"><strong>__TILE_UNC__</strong><span class="sub">1 − 2|P₁ − 0.5|</span></div></div>
        <div class="vis-tile" style="display:none;"><img id="imgMask" alt="Mask"></div>
      </div>
    </div>

    <div class="card" id="cmpCard" style="display:none;">
      <h2>__CMP_CARD_TITLE__<span id="cmpName">-</span>__CMP_CARD_END__</h2>
      <div class="cmp-grid">
        <div class="vis-tile"><img id="cmpRamfImg"><div class="vis-cap"><strong>RAMF-Net (Ours)</strong><span class="sub" id="cmpRamfStat">-</span></div></div>
        <div class="vis-tile"><img id="cmpBaseImg"><div class="vis-cap"><strong id="cmpBaseTitle">Baseline</strong><span class="sub" id="cmpBaseStat">-</span></div></div>
      </div>
    </div>

    <div class="card" id="batchCard" style="display:none;">
      <h2>
        <span>__BATCH_TITLE__</span>
        <button class="btn btn-ghost" onclick="exportBatchCsv()">__EXPORT_CSV__</button>
      </h2>
      <div style="overflow-x:auto;">
        <table id="batchTable"><thead><tr><th>__TH_FILE__</th><th>__TH_SIZE__</th><th>__TH_LESIONS__</th><th>__TH_AREA__</th><th>__TH_CONF__</th><th>__TH_LAT__</th></tr></thead><tbody></tbody></table>
      </div>
    </div>

    <div class="card">
      <h2>__RSCAF_TITLE__ <span class="sub" style="font-weight:400;">__RSCAF_SUB__</span></h2>
      <svg id="weightSvg" viewBox="0 0 760 210"></svg>
    </div>
  </section>
</div>

<script>
const PAGE_LANG = __PAGE_LANG_JSON__;
const T = __UI_JS_JSON__;
let currentMode = null;
let lastBatchRows = [];

async function init() {
  const res = await fetch(`/api/info?lang=${PAGE_LANG}`);
  const info = await res.json();
  document.getElementById('devBadge').textContent = `${info.device_name} · ${info.precision}`;
  document.getElementById('paramBadge').textContent = `RAMF-Net: ${(info.params_ramf/1e6).toFixed(2)}M`;
  document.getElementById('latBadge').textContent = `${T.js_warmup_prefix}${info.warmup_ms} ms`;

  const sl = document.getElementById('sampleList');
  sl.innerHTML = info.samples.map(s =>
    `<button class="sample-btn" data-id="${s.id}" onclick="runSample('${s.id.replace(/'/g, "\\'")}', this)">${s.label}</button>`
  ).join('') || `<div class="sub">${T.js_no_samples}</div>`;

  if (info.samples.length > 0) {
    const firstBtn = sl.querySelector('.sample-btn');
    runSample(info.samples[0].id, firstBtn);
  }
}

function setLoading(on) {
  document.getElementById('spin').classList.toggle('on', on);
  document.getElementById('runBtn').disabled = on;
}

async function runSample(sampleId, btnEl) {
  currentMode = { type: 'sample', id: sampleId };
  document.querySelectorAll('.sample-btn').forEach(b => b.classList.remove('active'));
  if (btnEl) btnEl.classList.add('active');
  await executePredict({ sample_id: sampleId });
}

async function rerunCurrent() {
  if (!currentMode) return;
  if (currentMode.type === 'sample') await executePredict({ sample_id: currentMode.id });
  else if (currentMode.type === 'file') await uploadFiles([currentMode.file]);
}

async function executePredict(bodyObj) {
  setLoading(true);
  try {
    bodyObj.threshold = parseFloat(document.getElementById('thrSlider').value);
    bodyObj.compare_model = document.getElementById('cmpSelect').value || '';
    bodyObj.lang = PAGE_LANG;
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(bodyObj),
    });
    const d = await res.json();
    if (d.error) { alert(T.js_infer_err + d.error); return; }
    renderSingleResult(d);
    document.getElementById('batchCard').style.display = 'none';
  } catch (e) {
    alert(T.js_req_err + e);
  } finally {
    setLoading(false);
  }
}

async function uploadFiles(files) {
  if (!files || !files.length) return;
  if (files.length === 1) {
    const f = files[0];
    currentMode = { type: 'file', file: f };
    document.querySelectorAll('.sample-btn').forEach(b => b.classList.remove('active'));
    const b64 = await fileToBase64(f);
    await executePredict({ image_b64: b64, filename: f.name });
    return;
  }
  setLoading(true);
  lastBatchRows = [];
  const tbody = document.querySelector('#batchTable tbody');
  tbody.innerHTML = '';
  document.getElementById('batchCard').style.display = 'block';
  try {
    for (const f of files) {
      const b64 = await fileToBase64(f);
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_b64: b64,
          filename: f.name,
          threshold: parseFloat(document.getElementById('thrSlider').value),
          compare_model: document.getElementById('cmpSelect').value || '',
          lang: PAGE_LANG,
        }),
      });
      const d = await res.json();
      if (!d.error) {
        renderSingleResult(d);
        const r = d.ramf;
        lastBatchRows.push({
          filename: d.case_name,
          size: `${r.image_size[0]}x${r.image_size[1]}`,
          lesions: r.lesion_count,
          area_pct: r.area_pct,
          conf_pct: r.mean_conf_pct,
          latency_ms: d.latency_ms,
        });
        tbody.innerHTML += `<tr><td>${d.case_name}</td><td>${r.image_size[0]}×${r.image_size[1]}</td><td>${r.lesion_count}</td><td>${r.area_pct}%</td><td>${r.mean_conf_pct}%</td><td>${d.latency_ms} ms</td></tr>`;
      }
    }
  } finally {
    setLoading(false);
  }
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(fr.result);
    fr.onerror = reject;
    fr.readAsDataURL(file);
  });
}

function renderSingleResult(d) {
  const r = d.ramf;
  document.getElementById('caseTitle').textContent = `${T.js_case_prefix}${d.case_name}`;
  document.getElementById('kDetect').textContent = r.polyp_detected ? T.js_detected : T.js_not_detected;
  document.getElementById('kDetect').style.color = r.polyp_detected ? '#c9302c' : '#138a52';
  document.getElementById('kCount').textContent = `${r.lesion_count}${T.js_count_unit}`;
  document.getElementById('kArea').textContent = `${r.area_pct}%`;
  document.getElementById('kConf').textContent = `${r.mean_conf_pct}%`;
  const fps = (1000 / Math.max(0.1, d.latency_ms)).toFixed(1);
  document.getElementById('kLat').textContent = `${d.latency_ms} ms (${fps} FPS)`;
  document.getElementById('szLbl').textContent = `${r.image_size[0]} × ${r.image_size[1]}`;

  if (r.gt_metrics) {
    document.getElementById('kGtBox').style.display = 'block';
    document.getElementById('kGt').textContent = `${r.gt_metrics.dice}% / ${r.gt_metrics.iou}% / ${r.gt_metrics.bf1}%`;
  } else {
    document.getElementById('kGtBox').style.display = 'none';
  }

  document.getElementById('imgOrig').src = r.images.original;
  document.getElementById('imgOverlay').src = r.images.overlay;
  document.getElementById('imgProb').src = r.images.prob_map;
  document.getElementById('imgUnc').src = r.images.uncertainty_map;
  document.getElementById('imgMask').src = r.images.mask;

  const cmpCard = document.getElementById('cmpCard');
  if (d.compare) {
    cmpCard.style.display = 'block';
    document.getElementById('cmpName').textContent = d.compare.label;
    document.getElementById('cmpBaseTitle').textContent = d.compare.label;
    document.getElementById('cmpRamfImg').src = r.images.overlay;
    document.getElementById('cmpBaseImg').src = d.compare.result.images.overlay;
    const rTxt = r.gt_metrics ? `Dice ${r.gt_metrics.dice}% · ${d.latency_ms} ms` : `${T.js_area_prefix}${r.area_pct}% · ${d.latency_ms} ms`;
    const cRes = d.compare.result;
    const cTxt = cRes.gt_metrics ? `Dice ${cRes.gt_metrics.dice}% · ${d.compare.latency_ms} ms` : `${T.js_area_prefix}${cRes.area_pct}% · ${d.compare.latency_ms} ms`;
    document.getElementById('cmpRamfStat').textContent = rTxt;
    document.getElementById('cmpBaseStat').textContent = cTxt;
  } else {
    cmpCard.style.display = 'none';
  }

  drawWeights(d.diagnostics);
  renderHistory(d.history || []);
}

function drawWeights(diags) {
  const svg = document.getElementById('weightSvg');
  if (!diags || !diags.stage1) { svg.innerHTML = ''; return; }
  const stages = ['stage1', 'stage2', 'stage3', 'stage4'];
  const stageLabels = ['Stage 1 (1/4)', 'Stage 2 (1/8)', 'Stage 3 (1/16)', 'Stage 4 (1/32)'];
  const colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444'];
  const scaleNames = ['E1 (1/4)', 'E2 (1/8)', 'E3 (1/16)', 'E4 (1/32)'];
  const W = 760, H = 210, padL = 48, padR = 20, padT = 26, padB = 38;
  const maxV = 0.45;
  const sy = v => H - padB - (v / maxV) * (H - padT - padB);
  const groupW = (W - padL - padR) / 4;
  const barW = 24;

  let html = '';
  for (let g = 0; g <= 4; g++) {
    const val = (g * 0.1).toFixed(1);
    const y = sy(g * 0.1);
    html += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#e5edf6" stroke-dasharray="3,3"/>`;
    html += `<text x="${padL-8}" y="${y+4}" text-anchor="end" font-size="10.5" fill="#5c6c84">${val}</text>`;
  }
  const yUnif = sy(0.25);
  html += `<line x1="${padL}" y1="${yUnif}" x2="${W-padR}" y2="${yUnif}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>`;
  html += `<text x="${W-padR-2}" y="${yUnif-4}" text-anchor="end" font-size="10" fill="#475569">${T.js_uniform_lbl}</text>`;

  stages.forEach((st, si) => {
    const sd = diags[st];
    const cx = padL + groupW * (si + 0.5);
    sd.weights.forEach((w, wi) => {
      const bx = cx + (wi - 2) * (barW + 4) + 2;
      const by = sy(w);
      const bh = (H - padB) - by;
      html += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="3" fill="${colors[wi]}"/>`;
      html += `<text x="${bx + barW/2}" y="${by - 4}" text-anchor="middle" font-size="9.5" fill="#1e293b">${w.toFixed(2)}</text>`;
    });
    html += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#0f294a">${stageLabels[si]}</text>`;
    html += `<text x="${cx}" y="${H - 5}" text-anchor="middle" font-size="10" fill="#64748b">γ = ${sd.gamma.toFixed(2)}</text>`;
  });

  scaleNames.forEach((sn, idx) => {
    const lx = padL + idx * 105;
    html += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${colors[idx]}"/>`;
    html += `<text x="${lx + 14}" y="15" font-size="10.5" fill="#334155">${sn}</text>`;
  });
  svg.innerHTML = html;
}

function renderHistory(hist) {
  const hb = document.getElementById('histBox');
  if (!hist.length) { hb.textContent = T.no_history; return; }
  hb.innerHTML = hist.slice(0, 8).map(h =>
    `<div style="padding:5px 0;border-bottom:1px solid #edf1f7;display:flex;justify-content:space-between;gap:6px;">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${h.case_name}</span>
      <span style="color:#1a66cc;white-space:nowrap;">${h.area_pct}% · ${h.latency_ms}ms</span>
    </div>`
  ).join('');
}

function downloadImg(id, fname) {
  const src = document.getElementById(id).src;
  if (!src) return;
  const a = document.createElement('a');
  a.href = src; a.download = fname; a.click();
}

function exportBatchCsv() {
  if (!lastBatchRows.length) return;
  const header = 'filename,size,lesions,area_pct,mean_conf_pct,latency_ms\n';
  const body = lastBatchRows.map(r => `${r.filename},${r.size},${r.lesions},${r.area_pct},${r.conf_pct},${r.latency_ms}`).join('\n');
  const blob = new Blob([header + body], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'ramf_batch_screening.csv'; a.click();
}

const dz = document.getElementById('dropzone');
const fi = document.getElementById('fileInput');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); uploadFiles(e.dataTransfer.files); });
fi.addEventListener('change', e => uploadFiles(e.target.files));

init();
</script>
</body>
</html>
"""


def render_app_html(lang: str) -> str:
    lang = "en" if lang == "en" else "zh"
    t = UI_TEXT[lang]
    html = APP_HTML_TEMPLATE
    for k, v in t.items():
        html = html.replace(f"__{k.upper()}__", v)
    switch_href = "/zh" if lang == "en" else "/en"
    switch_label = "ZH" if lang == "en" else "EN"
    html = html.replace("__SWITCH_HREF__", switch_href)
    html = html.replace("__SWITCH_LABEL__", switch_label)
    html = html.replace("__PAGE_LANG_JSON__", json.dumps(lang))
    html = html.replace("__UI_JS_JSON__", json.dumps(t, ensure_ascii=False))
    return html


APP_HTML_CACHE = {
    "zh": render_app_html("zh").encode("utf-8"),
    "en": render_app_html("en").encode("utf-8"),
}

CMP_LABELS = {
    "deeplabv3p": "DeepLabV3+ (ResNet-50)",
    "unet": "U-Net (Original)",
    "att_unet": "Attention U-Net (Original)",
    "unetpp": "UNet++ (Original)",
    "naive_asff": "Naive ASFF (PVTv2-B2)",
}


def make_handler(default_lang: str = "zh"):
    class WebAppHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                lang = qs.get("lang", [default_lang])[0]
                lang = "en" if lang == "en" else "zh"
                self._send(200, APP_HTML_CACHE[lang], "text/html; charset=utf-8")
                return
            if parsed.path in ("/en", "/en/"):
                self._send(200, APP_HTML_CACHE["en"], "text/html; charset=utf-8")
                return
            if parsed.path in ("/zh", "/zh/"):
                self._send(200, APP_HTML_CACHE["zh"], "text/html; charset=utf-8")
                return
            if parsed.path == "/api/info":
                assert MANAGER is not None
                lang = qs.get("lang", [default_lang])[0]
                lang = "en" if lang == "en" else "zh"
                lbl_key = "label_en" if lang == "en" else "label_zh"
                dev_name = torch.cuda.get_device_name(0) if MANAGER.device.type == "cuda" else "CPU"
                self._send_json(200, {
                    "model": "RAMF-Net (PVTv2-B2 + RSCAF + UGFSF)",
                    "lang": lang,
                    "device": str(MANAGER.device),
                    "device_name": dev_name,
                    "precision": "FP16 AMP" if MANAGER.device.type == "cuda" else "FP32",
                    "input_size": MANAGER.input_size,
                    "params_ramf": MANAGER.params["ramf_full"],
                    "warmup_ms": MANAGER.warmup_ms,
                    "samples": [{"id": s["id"], "dataset": s["dataset"], "label": s[lbl_key]} for s in DEMO_SAMPLES],
                })
                return
            self._send(404, b"Not Found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/api/predict":
                self._send_json(404, {"error": "Not found"})
                return
            assert MANAGER is not None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                lang = str(payload.get("lang", default_lang)).strip().lower()
                lang = "en" if lang == "en" else "zh"
                lbl_key = "label_en" if lang == "en" else "label_zh"
                threshold = float(payload.get("threshold", 0.5))
                threshold = max(0.05, min(0.95, threshold))
                compare_model = str(payload.get("compare_model", "")).strip()

                gt_bin = None
                if payload.get("sample_id"):
                    sid = str(payload["sample_id"])
                    if sid not in DEMO_MAP:
                        self._send_json(400, {"error": f"Unknown sample_id: {sid}"})
                        return
                    s = DEMO_MAP[sid]
                    rgb = Image.open(s["image_path"]).convert("RGB")
                    gt_bin = (np.asarray(Image.open(s["mask_path"]).convert("L")) >= 128).astype(np.uint8)
                    case_name = s[lbl_key]
                elif payload.get("image_b64"):
                    b64 = str(payload["image_b64"])
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    rgb = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    case_name = str(payload.get("filename", "uploaded_image.png"))
                else:
                    self._send_json(400, {"error": "Provide sample_id or image_b64"})
                    return

                prob, lat_ms, diags = MANAGER.predict(rgb, "ramf_full")
                ramf_res = analyze_prediction(rgb, prob, threshold, gt_bin=gt_bin)

                cmp_out = None
                if compare_model:
                    c_prob, c_lat, _ = MANAGER.predict(rgb, compare_model)
                    cmp_out = {
                        "model": compare_model,
                        "label": CMP_LABELS.get(compare_model, compare_model),
                        "latency_ms": c_lat,
                        "result": analyze_prediction(rgb, c_prob, threshold, gt_bin=gt_bin),
                    }

                hist = HISTORY_LOGS[lang]
                hist.insert(0, {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "case_name": case_name,
                    "area_pct": ramf_res["area_pct"],
                    "latency_ms": lat_ms,
                })
                del hist[MAX_HISTORY:]

                self._send_json(200, {
                    "case_name": case_name,
                    "threshold": threshold,
                    "latency_ms": lat_ms,
                    "ramf": ramf_res,
                    "diagnostics": diags,
                    "compare": cmp_out,
                    "history": hist,
                })
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return WebAppHandler


def main() -> None:
    global MANAGER, RUNS_DIR, DATA_ROOT, DEMO_SAMPLES, DEMO_MAP
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    p.add_argument("--en-port", type=int, default=0, help="Optional secondary port serving the pure English edition from the same GPU process.")
    p.add_argument("--runs-dir", default=str(RUNS_DIR), help="Directory containing trained run checkpoints (e.g. ramf_full_seed42/best.pt).")
    p.add_argument("--data-root", default=str(DATA_ROOT), help="Optional dataset root containing TestDataset/ for built-in demo samples.")
    args = p.parse_args()

    RUNS_DIR = Path(args.runs_dir).resolve()
    DATA_ROOT = Path(args.data_root).resolve()
    DEMO_SAMPLES = discover_demo_samples(DATA_ROOT)
    DEMO_MAP = {s["id"]: s for s in DEMO_SAMPLES}

    print("Loading RAMF-Net model onto device...", flush=True)
    MANAGER = ModelManager(input_size=352)

    if args.en_port and args.en_port != args.port:
        en_server = ThreadingHTTPServer((args.host, args.en_port), make_handler("en"))
        t_en = threading.Thread(target=en_server.serve_forever, daemon=True)
        t_en.start()
        print(f"RAMF-Net Web App (English Edition) ready on http://{args.host}:{args.en_port}", flush=True)

    print(
        f"RAMF-Net Web App ({args.lang.upper()}) ready on http://{args.host}:{args.port} "
        f"(device={MANAGER.device}, warmup={MANAGER.warmup_ms} ms, demo_samples={len(DEMO_SAMPLES)})",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.lang))
    server.serve_forever()


if __name__ == "__main__":
    main()
