"""Training and 5-dataset evaluation script for Scheme A (RAMF-Net) experiments.

Protocol guarantees:
  - Train/Val split strictly on TrainDataset (1,450 images: Kvasir 900 + ClinicDB 550),
    stratified by source and grouped by exact decoded image SHA256 (90% train / 10% val).
  - Checkpoint selection strictly on held-out validation mDice (never test-set peeking).
  - Native-resolution test evaluation on all 5 datasets without min-max score inflation:
      Kvasir (100), CVC-ClinicDB (62), CVC-ColonDB (380), CVC-300 (60), ETIS-LaribPolypDB (196).
  - Records per-image Dice, IoU, Precision, Recall, F2, Boundary F1 (tol=2px),
    polyp area ratio, and adaptive scale routing diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy.ndimage import binary_dilation, binary_erosion
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import RAMFPolypNet, VARIANTS, deep_supervision_loss

DEFAULT_DATA_ROOT = Path(os.environ.get("RAMF_DATA_ROOT", "./data"))
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
TEST_DATASETS = ("Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB")
SIZE_BINS = (
    ("<1%", 0.0, 0.01),
    ("1%-5%", 0.01, 0.05),
    ("5%-20%", 0.05, 0.20),
    (">=20%", 0.20, 1.01),
)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[str, str, str]]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    imgs = {p.stem: p for p in sorted(image_dir.iterdir()) if p.suffix.lower() in exts}
    msks = {p.stem: p for p in sorted(mask_dir.iterdir()) if p.suffix.lower() in exts}
    if imgs.keys() != msks.keys():
        raise ValueError(f"Unpaired images/masks in {image_dir} vs {mask_dir}")
    return [(k, str(imgs[k]), str(msks[k])) for k in sorted(imgs)]


def _resolve_split_entries(entries: List[List[str]], data_root: Path) -> List[List[str]]:
    resolved = []
    for k, ip, mp in entries:
        p_i = Path(ip)
        p_m = Path(mp)
        if not p_i.is_absolute():
            p_i = data_root / p_i
        if not p_m.is_absolute():
            p_m = data_root / p_m
        resolved.append([k, str(p_i), str(p_m)])
    return resolved


def get_or_create_split(data_root: Path, split_path: Path, split_seed: int = 42) -> dict:
    repo_split = Path(__file__).resolve().parent / "splits" / split_path.name
    if not split_path.exists() and repo_split.exists():
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(repo_split.read_text(encoding="utf-8"), encoding="utf-8")
    if split_path.exists():
        obj = json.loads(split_path.read_text(encoding="utf-8"))
        obj["train"] = _resolve_split_entries(obj["train"], data_root)
        obj["val"] = _resolve_split_entries(obj["val"], data_root)
        return obj

    train_dir = data_root / "TrainDataset"
    pairs = collect_pairs(train_dir / "image", train_dir / "masks")
    groups: Dict[str, Dict[str, List[Tuple[str, str, str]]]] = {"ClinicDB": {}, "Kvasir": {}}
    for key, img_p, msk_p in pairs:
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        source = "ClinicDB" if key.isdigit() else "Kvasir"
        groups[source].setdefault(digest, []).append((key, img_p, msk_p))

    rng = random.Random(split_seed)
    train_list, val_list = [], []
    for source in ("ClinicDB", "Kvasir"):
        vals = list(groups[source].values())
        rng.shuffle(vals)
        n_val = max(1, round(len(vals) * 0.10))
        val_list.extend(item for g in vals[:n_val] for item in g)
        train_list.extend(item for g in vals[n_val:] for item in g)

    split_obj = {
        "split_seed": split_seed,
        "train_count": len(train_list),
        "val_count": len(val_list),
        "train": train_list,
        "val": val_list,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(split_path, split_obj)
    return split_obj


def pil_to_tensor_norm(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.copy())


class CachedPolypTrainDataset(Dataset):
    """Caches base-resized (416x416) RGB+mask in RAM for fast multi-scale online augmentation."""

    def __init__(self, pairs: List[List[str]], cache_size: int = 416, augment: bool = True):
        self.augment = augment
        self.cache_size = cache_size
        self.samples: List[Tuple[Image.Image, Image.Image]] = []
        for _, img_p, msk_p in pairs:
            with Image.open(img_p) as im, Image.open(msk_p) as mk:
                rgb = im.convert("RGB")
                msk = mk.convert("L")
                if rgb.size != msk.size:
                    raise ValueError(f"Size mismatch: {img_p}")
                self.samples.append((
                    rgb.resize((cache_size, cache_size), Image.Resampling.BILINEAR),
                    msk.resize((cache_size, cache_size), Image.Resampling.NEAREST),
                ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        im, mk = self.samples[idx]
        if self.augment:
            if random.random() < 0.5:
                im, mk = ImageOps.mirror(im), ImageOps.mirror(mk)
            if random.random() < 0.5:
                im, mk = ImageOps.flip(im), ImageOps.flip(mk)
            if random.random() < 0.7:
                angle = random.uniform(-30.0, 30.0)
                im = im.rotate(angle, resample=Image.Resampling.BILINEAR)
                mk = mk.rotate(angle, resample=Image.Resampling.NEAREST)

        x = pil_to_tensor_norm(im)
        y = torch.from_numpy((np.asarray(mk) >= 128).astype(np.float32)).unsqueeze(0)
        return x, y


class EvalPolypDataset(Dataset):
    """Loads resized model input alongside native-resolution ground-truth mask."""

    def __init__(self, pairs: List[List[str]], input_size: int = 352):
        self.pairs = pairs
        self.input_size = input_size
        self.cache: List[Tuple[str, torch.Tensor, np.ndarray]] = []
        for key, img_p, msk_p in pairs:
            with Image.open(img_p) as im, Image.open(msk_p) as mk:
                rgb = im.convert("RGB")
                msk = mk.convert("L")
                if rgb.size != msk.size:
                    raise ValueError(f"Size mismatch: {img_p}")
                x = pil_to_tensor_norm(rgb.resize((input_size, input_size), Image.Resampling.BILINEAR))
                gt = (np.asarray(msk) >= 128).astype(np.uint8)
                self.cache.append((key, x, gt))

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        return self.cache[idx]


def boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, tol: int = 2) -> float:
    """Morphological Boundary F1 with `tol`-pixel tolerance."""
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    p_b = p ^ binary_erosion(p, border_value=0)
    g_b = g ^ binary_erosion(g, border_value=0)
    p_cnt = int(p_b.sum())
    g_cnt = int(g_b.sum())
    if p_cnt == 0 and g_cnt == 0:
        return 1.0
    if p_cnt == 0 or g_cnt == 0:
        return 0.0
    struct = np.ones((2 * tol + 1, 2 * tol + 1), dtype=bool)
    p_dil = binary_dilation(p_b, structure=struct)
    g_dil = binary_dilation(g_b, structure=struct)
    prec = float((p_b & g_dil).sum()) / p_cnt
    rec = float((g_b & p_dil).sum()) / g_cnt
    if prec + rec == 0.0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def compute_image_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, compute_bf1: bool = False) -> dict:
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())

    dice = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    iou = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 1.0
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f2_denom = 4.0 * prec + rec
    f2 = (5.0 * prec * rec / f2_denom) if f2_denom > 0 else 0.0
    area_ratio = float(g.mean())

    res = {
        "dice": dice,
        "iou": iou,
        "precision": prec,
        "recall": rec,
        "f2": f2,
        "area_ratio": area_ratio,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    if compute_bf1:
        res["bf1"] = boundary_f1(pred_bin, gt_bin, tol=2)
    return res


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    dataset: EvalPolypDataset,
    device: torch.device,
    batch_size: int = 8,
    compute_bf1: bool = False,
    collect_diag: bool = False,
) -> Tuple[dict, List[dict], dict]:
    model.eval()
    rows: List[dict] = []
    diag_accum: Dict[str, List[np.ndarray]] = {}
    gamma_vals: Dict[str, float] = {}

    n = len(dataset)
    for start in range(0, n, batch_size):
        batch = [dataset[i] for i in range(start, min(start + batch_size, n))]
        keys = [b[0] for b in batch]
        xs = torch.stack([b[1] for b in batch], dim=0).to(device, non_blocking=True)
        gts = [b[2] for b in batch]

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            if collect_diag and hasattr(model, "fusion_heads"):
                outs, diags = model(xs, return_diag=True)
            else:
                outs, diags = model(xs), {}
        logits = outs[0].float()

        if collect_diag and diags:
            for sname, d in diags.items():
                if "scale_weights" in d:
                    diag_accum.setdefault(sname, []).append(d["scale_weights"].cpu().numpy())
                if "gamma" in d:
                    gamma_vals[sname] = float(d["gamma"].item())

        for i, (key, gt) in enumerate(zip(keys, gts)):
            h, w = gt.shape
            prob = torch.sigmoid(
                F.interpolate(logits[i : i + 1], size=(h, w), mode="bilinear", align_corners=False)
            )[0, 0].cpu().numpy()
            pred_bin = (prob >= 0.5).astype(np.uint8)
            m = compute_image_metrics(pred_bin, gt, compute_bf1=compute_bf1)
            m["id"] = key
            rows.append(m)

    summary = {
        "n": len(rows),
        "mDice": float(np.mean([r["dice"] for r in rows])),
        "mIoU": float(np.mean([r["iou"] for r in rows])),
        "Precision": float(np.mean([r["precision"] for r in rows])),
        "Recall": float(np.mean([r["recall"] for r in rows])),
        "F2": float(np.mean([r["f2"] for r in rows])),
    }
    if compute_bf1:
        summary["BF1"] = float(np.mean([r["bf1"] for r in rows]))

    # Stratified metrics by polyp area ratio
    size_summary = {}
    for label, lo, hi in SIZE_BINS:
        sub = [r for r in rows if lo <= r["area_ratio"] < hi]
        size_summary[label] = {
            "n": len(sub),
            "mDice": float(np.mean([r["dice"] for r in sub])) if sub else None,
            "mIoU": float(np.mean([r["iou"] for r in sub])) if sub else None,
        }
    summary["by_size"] = size_summary

    diag_summary = {}
    if diag_accum:
        for sname, chunks in diag_accum.items():
            mat = np.concatenate(chunks, axis=0)  # (N, 4)
            diag_summary[sname] = {
                "mean_scale_weights": [round(float(v), 4) for v in mat.mean(axis=0)],
                "std_scale_weights": [round(float(v), 4) for v in mat.std(axis=0)],
            }
            if sname in gamma_vals:
                diag_summary[sname]["gamma"] = round(gamma_vals[sname], 4)

    return summary, rows, diag_summary


def evaluate_all_five(
    model: torch.nn.Module,
    data_root: Path,
    device: torch.device,
    out_dir: Path,
    tag: str,
    input_size: int = 352,
) -> dict:
    test_root = data_root / "TestDataset"
    results = {"tag": tag, "datasets": {}, "diagnostics": {}}
    all_rows_count = 0
    weighted_dice_sum = 0.0
    unseen_dices = []
    all_dices = []
    all_ious = []
    all_bf1s = []

    for ds_name in TEST_DATASETS:
        ds_dir = test_root / ds_name
        pairs = collect_pairs(ds_dir / "images", ds_dir / "masks")
        ds = EvalPolypDataset(pairs, input_size=input_size)
        summary, rows, diags = evaluate_dataset(
            model, ds, device, batch_size=8, compute_bf1=True, collect_diag=True
        )
        results["datasets"][ds_name] = summary
        if diags:
            results["diagnostics"][ds_name] = diags

        csv_path = out_dir / f"{tag}_{ds_name}_per_image.csv"
        fieldnames = ["id", "dice", "iou", "bf1", "precision", "recall", "f2", "area_ratio", "tp", "fp", "fn"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in fieldnames})

        all_dices.append(summary["mDice"])
        all_ious.append(summary["mIoU"])
        all_bf1s.append(summary["BF1"])
        weighted_dice_sum += summary["mDice"] * summary["n"]
        all_rows_count += summary["n"]
        if ds_name in ("CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"):
            unseen_dices.append(summary["mDice"])

    results["aggregates"] = {
        "mean5_mDice": float(np.mean(all_dices)),
        "mean5_mIoU": float(np.mean(all_ious)),
        "mean5_BF1": float(np.mean(all_bf1s)),
        "unseen3_mDice": float(np.mean(unseen_dices)),
        "weighted_798_mDice": float(weighted_dice_sum / max(all_rows_count, 1)),
    }
    return results


def train_variant(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Disable cuDNN benchmark for stochastic multi-scale inputs to avoid per-shape autotune overhead
    torch.backends.cudnn.benchmark = False
    seed_everything(args.seed)

    exp_root = Path(args.exp_root).resolve()
    run_dir = exp_root / f"{args.variant}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    split_path = exp_root / f"split_seed{args.split_seed}.json"
    split = get_or_create_split(Path(args.data_root), split_path, split_seed=args.split_seed)
    split_hash = sha256_file(split_path)

    print(
        f"=== Starting {args.variant} (seed={args.seed}, epochs={args.epochs}, "
        f"bs={args.batch_size}, scales={args.scales}) ===",
        flush=True,
    )
    print(f"Split: train={split['train_count']}, val={split['val_count']}, sha256={split_hash[:12]}", flush=True)

    train_ds = CachedPolypTrainDataset(split["train"], cache_size=max(args.scales), augment=True)
    val_ds = EvalPolypDataset(split["val"], input_size=args.eval_size)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=g,
    )

    seed_everything(args.seed)
    model = RAMFPolypNet(variant=args.variant, channels=args.channels, pretrained=True).to(device)
    params_total = sum(p.numel() for p in model.parameters())
    params_decoder = params_total - sum(p.numel() for p in model.backbone.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    config = {
        "variant": args.variant,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "split_sha256": split_hash,
        "model_sha256": sha256_file(Path(__file__).resolve().parent / "model.py"),
        "train_sha256": sha256_file(Path(__file__).resolve()),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "channels": args.channels,
        "scales": args.scales,
        "eval_size": args.eval_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "params_total": params_total,
        "params_decoder": params_decoder,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    write_json(run_dir / "config.json", config)

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = -1
    history: List[dict] = []
    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"

    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        best_val_dice = ck["best_val_dice"]
        best_epoch = ck["best_epoch"]
        history = ck["history"]
        random.setstate(ck["py_rng"])
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
        print(f"Resumed from epoch {ck['epoch']} (best val Dice={best_val_dice:.4f} @ ep{best_epoch})", flush=True)

    t_start_all = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y in train_loader:
            scale = random.choice(args.scales)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if x.shape[-1] != scale:
                x = F.interpolate(x, size=(scale, scale), mode="bilinear", align_corners=False)
                y = F.interpolate(y, size=(scale, scale), mode="nearest")
            # Fast GPU photometric jitter (mild contrast/brightness for cross-center robustness)
            if random.random() < 0.5:
                b_size = x.shape[0]
                gain = torch.empty((b_size, 1, 1, 1), device=device).uniform_(0.88, 1.12)
                bias = torch.empty((b_size, 1, 1, 1), device=device).uniform_(-0.15, 0.15)
                x = x * gain + bias

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outs = model(x)
                loss = deep_supervision_loss(outs, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(steps, 1)
        val_summary, _, _ = evaluate_dataset(
            model, val_ds, device, batch_size=8, compute_bf1=False, collect_diag=False
        )
        val_dice = val_summary["mDice"]
        val_iou = val_summary["mIoU"]
        ep_sec = time.perf_counter() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_mDice": round(val_dice, 6),
            "val_mIoU": round(val_iou, 6),
            "lr": lr_now,
            "seconds": round(ep_sec, 2),
        }
        history.append(rec)

        improved = val_dice > best_val_dice
        if improved:
            best_val_dice = val_dice
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "val_mDice": val_dice,
                    "val_mIoU": val_iou,
                    "model": model.state_dict(),
                },
                best_ckpt,
            )

        torch.save(
            {
                "epoch": epoch,
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            last_ckpt,
        )
        write_json(run_dir / "history.json", {"history": history})
        write_json(
            run_dir / "status.json",
            {
                "state": "running",
                "epoch": epoch,
                "total_epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_val_mDice": round(best_val_dice, 6),
                "last_epoch_sec": round(ep_sec, 2),
            },
        )
        if epoch == 1 or epoch % 5 == 0 or improved or epoch == args.epochs:
            mark = " *BEST*" if improved else ""
            print(
                f"[{args.variant}] ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f} "
                f"| valDice={val_dice*100:.2f}% valIoU={val_iou*100:.2f}% "
                f"| lr={lr_now:.2e} | {ep_sec:.1f}s{mark}",
                flush=True,
            )

    total_train_sec = time.perf_counter() - t_start_all
    if args.skip_test:
        write_json(
            run_dir / "status.json",
            {
                "state": "probe_passed",
                "epoch": args.epochs,
                "best_epoch": best_epoch,
                "best_val_mDice": round(best_val_dice, 6),
                "total_train_sec": round(total_train_sec, 2),
            },
        )
        print(f"Probe finished in {total_train_sec:.1f}s (test skipped).", flush=True)
        return

    # Final 5-dataset test evaluation (best-validation primary + last-epoch supplementary)
    print(f"Evaluating best checkpoint (ep {best_epoch}) on 5 test datasets...", flush=True)
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    best_results = evaluate_all_five(model, Path(args.data_root), device, run_dir, "best", args.eval_size)

    print(f"Evaluating last checkpoint (ep {args.epochs}) on 5 test datasets...", flush=True)
    last_state = torch.load(last_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(last_state["model"])
    last_results = evaluate_all_five(model, Path(args.data_root), device, run_dir, "last", args.eval_size)

    final_report = {
        "variant": args.variant,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_mDice": best_val_dice,
        "total_train_sec": round(total_train_sec, 2),
        "params_total": params_total,
        "params_decoder": params_decoder,
        "best_val_test": best_results,
        "last_epoch_test": last_results,
    }
    write_json(run_dir / "test_results.json", final_report)
    write_json(
        run_dir / "status.json",
        {
            "state": "completed",
            "epoch": args.epochs,
            "best_epoch": best_epoch,
            "best_val_mDice": round(best_val_dice, 6),
            "total_train_sec": round(total_train_sec, 2),
            "mean5_mDice": round(best_results["aggregates"]["mean5_mDice"] * 100, 2),
            "unseen3_mDice": round(best_results["aggregates"]["unseen3_mDice"] * 100, 2),
        },
    )

    agg = best_results["aggregates"]
    print(
        f"=== COMPLETED {args.variant} (best ep {best_epoch}) | "
        f"5-avg Dice={agg['mean5_mDice']*100:.2f}% | Unseen-3 Dice={agg['unseen3_mDice']*100:.2f}% | "
        f"5-avg IoU={agg['mean5_mIoU']*100:.2f}% | 5-avg BF1={agg['mean5_BF1']*100:.2f}% ===",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--exp-root", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--scales", type=int, nargs="+", default=[288, 352, 416])
    p.add_argument("--eval-size", type=int, default=352)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_variant(parse_args())
