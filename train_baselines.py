"""Train and evaluate classic comparative baselines under the exact RAMF-Net protocol.

Reuses the identical split_seed42.json (1,305 train / 145 val), augmentations,
multi-scale schedule [288, 352, 416], Structure Loss (wBCE + wIoU), AdamW + Cosine,
best-validation checkpoint selection, and native-resolution 5-dataset evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from baselines import BASELINE_MODELS, build_baseline
from model import deep_supervision_loss, structure_loss
from train import (
    DEFAULT_DATA_ROOT,
    CachedPolypTrainDataset,
    EvalPolypDataset,
    evaluate_all_five,
    evaluate_dataset,
    get_or_create_split,
    seed_everything,
    sha256_file,
    write_json,
)


def compute_loss(outputs, mask: torch.Tensor, model_name: str = "") -> torch.Tensor:
    if len(outputs) == 1:
        return structure_loss(outputs[0], mask)
    return deep_supervision_loss(outputs, mask)


def train_baseline(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    seed_everything(args.seed)

    exp_root = Path(args.exp_root).resolve()
    run_dir = exp_root / f"cmp_{args.model}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    split_path = exp_root / f"split_seed{args.split_seed}.json"
    split = get_or_create_split(Path(args.data_root), split_path, split_seed=args.split_seed)
    split_hash = sha256_file(split_path)

    print(
        f"=== Starting baseline [{args.model}] (seed={args.seed}, epochs={args.epochs}, "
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
    model = build_baseline(args.model, pretrained=True).to(device)
    params_total = sum(p.numel() for p in model.parameters())
    params_decoder = params_total

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    config = {
        "model": args.model,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "split_sha256": split_hash,
        "baselines_sha256": sha256_file(Path(__file__).resolve().parent / "baselines.py"),
        "train_sha256": sha256_file(Path(__file__).resolve()),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "scales": args.scales,
        "eval_size": args.eval_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "params_total": params_total,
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
        print(f"Resumed {args.model} from ep {ck['epoch']} (best valDice={best_val_dice:.4f})", flush=True)

    t_start_all = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0

        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0
        scale = random.choice(args.scales)
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            if accum_cnt == 0:
                scale = random.choice(args.scales)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if x.shape[-1] != scale:
                x = F.interpolate(x, size=(scale, scale), mode="bilinear", align_corners=False)
                y = F.interpolate(y, size=(scale, scale), mode="nearest")
            if random.random() < 0.5:
                b_size = x.shape[0]
                gain = torch.empty((b_size, 1, 1, 1), device=device).uniform_(0.88, 1.12)
                bias = torch.empty((b_size, 1, 1, 1), device=device).uniform_(-0.15, 0.15)
                x = x * gain + bias

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outs = model(x)
                loss = compute_loss(outs, y, args.model)
            scaler.scale(loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            steps += 1
            accum_cnt += 1

            if accum_cnt == args.grad_accum or batch_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0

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
                f"[{args.model}] ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f} "
                f"| valDice={val_dice*100:.2f}% valIoU={val_iou*100:.2f}% "
                f"| lr={lr_now:.2e} | {ep_sec:.1f}s{mark}",
                flush=True,
            )

    total_train_sec = (
        sum(float(r.get("seconds", 0.0)) for r in history)
        if history else (time.perf_counter() - t_start_all)
    )

    print(f"Evaluating best checkpoint (ep {best_epoch}) on 5 test datasets...", flush=True)
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    best_results = evaluate_all_five(model, Path(args.data_root), device, run_dir, "best", args.eval_size)

    print(f"Evaluating last checkpoint (ep {args.epochs}) on 5 test datasets...", flush=True)
    last_state = torch.load(last_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(last_state["model"])
    last_results = evaluate_all_five(model, Path(args.data_root), device, run_dir, "last", args.eval_size)

    final_report = {
        "model": args.model,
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
        f"=== COMPLETED {args.model} (best ep {best_epoch}) | "
        f"5-avg Dice={agg['mean5_mDice']*100:.2f}% | Unseen-3 Dice={agg['unseen3_mDice']*100:.2f}% | "
        f"5-avg IoU={agg['mean5_mIoU']*100:.2f}% | 5-avg BF1={agg['mean5_BF1']*100:.2f}% ===",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=BASELINE_MODELS)
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--exp-root", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--scales", type=int, nargs="+", default=[288, 352, 416])
    p.add_argument("--eval-size", type=int, default=352)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_baseline(parse_args())
