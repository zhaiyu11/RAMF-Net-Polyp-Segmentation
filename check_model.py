"""Unit checks, shared-init audit, gradient check, and VRAM benchmark for RAMF-Net."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from model import RAMFPolypNet, VARIANTS, deep_supervision_loss


def seed_all(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    summary = {"device": str(device), "variants": {}}
    baseline_shared = None

    for variant in VARIANTS:
        seed_all(42)
        model = RAMFPolypNet(variant=variant, channels=64, pretrained=True).to(device)
        params_total = sum(p.numel() for p in model.parameters())
        params_backbone = sum(p.numel() for p in model.backbone.parameters())
        params_decoder = params_total - params_backbone

        # Verify shared parameter initializations match baseline bit-for-bit
        shared_keys = [
            k for k in model.state_dict()
            if k.startswith(("backbone.", "proj.", "dec1.", "dec2.", "dec3.", "dec4.",
                             "head1.", "head2.", "head3.", "head4."))
        ]
        if baseline_shared is None:
            baseline_shared = {k: model.state_dict()[k].detach().cpu().clone() for k in shared_keys}
        else:
            for k in shared_keys:
                assert torch.equal(baseline_shared[k], model.state_dict()[k].detach().cpu()), (
                    f"Shared param mismatch on {variant}: {k}"
                )

        # Check multi-scale forward + backward + AMP VRAM at worst-case 416x416 batch=8
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        model.train()
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        for sz in (288, 352, 416):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(8, 3, sz, sz, device=device)
            y = (torch.rand(8, 1, sz, sz, device=device) > 0.7).float()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outs, diags = model(x, return_diag=True)
                assert len(outs) == 4 and all(o.shape == (8, 1, sz, sz) for o in outs)
                if variant in ("ramf_rscaf", "ramf_full") and sz == 288:
                    # Verify initial scale weights start strictly at uniform 0.25
                    for sname, d in diags.items():
                        w = d["scale_weights"]
                        assert torch.allclose(w, torch.full_like(w, 0.25), atol=1e-5), (
                            f"{variant} {sname} init weights not uniform: {w[0]}"
                        )
                loss = deep_supervision_loss(outs, y)
            scaler.scale(loss).backward()
            if sz == 416:
                zero_grads = []
                nonfinite = []
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if p.grad is None or p.grad.abs().sum().item() == 0.0:
                        zero_grads.append(name)
                    elif not torch.isfinite(p.grad).all():
                        nonfinite.append(name)
                assert not nonfinite, f"Non-finite grads in {variant}: {nonfinite}"
                # Note: gamma_logit has 0 grad on step 0 because w_adapt == 1/4 identically;
                # verify it gets non-zero grad after 1 optimizer step below!
                allowed_step0 = {
                    f"fusion_heads.{i}.gamma_logit" for i in range(4)
                } if variant in ("ramf_rscaf", "ramf_full") else set()
                unexpected_zero = [g for g in zero_grads if g not in allowed_step0]
                assert not unexpected_zero, f"Zero grads in {variant}: {unexpected_zero}"
            scaler.step(opt)
            scaler.update()

        # Verify step-2 grad for gamma_logit in RSCAF variants
        if variant in ("ramf_rscaf", "ramf_full"):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(4, 3, 352, 352, device=device)
            y = (torch.rand(4, 1, 352, 352, device=device) > 0.7).float()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outs = model(x)
                loss = deep_supervision_loss(outs, y)
            scaler.scale(loss).backward()
            for i in range(4):
                g = model.fusion_heads[i].gamma_logit.grad
                assert g is not None and torch.isfinite(g).all() and g.abs().item() > 0.0, (
                    f"{variant} stage{i+1} gamma_logit still zero grad at step 2!"
                )

        peak_vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
        )

        # Quick inference FPS benchmark at 352x352 batch=1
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

        summary["variants"][variant] = {
            "params_total": params_total,
            "params_backbone": params_backbone,
            "params_decoder": params_decoder,
            "peak_vram_gb_bs8_416": round(peak_vram_gb, 3),
            "fps_352_amp": round(fps, 1),
        }
        print(
            f"[PASS] {variant:12s} | total={params_total:,} (dec={params_decoder:,}) "
            f"| peakVRAM@bs8,416={peak_vram_gb:.2f} GB | FPS@352={fps:.1f}"
        )
        del model, opt, scaler

    out_path = Path(__file__).resolve().parent / "check_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved check summary to {out_path}")


if __name__ == "__main__":
    main()
