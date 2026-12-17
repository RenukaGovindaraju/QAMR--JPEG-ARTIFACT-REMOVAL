import os
import time
import math
import random
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_bitstream_libjpeg import RealBitstreamJPEGDataset
from model_qamr_v12 import QAMRNetBitstreamV11
from losses_joint_metric_etaexp import JointMetricLoss
from losses_qc_experiment import quantization_cell_loss


def load_model_strict(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(ck, dict):
        raise RuntimeError("Checkpoint is not a dictionary.")

    if "model" in ck:
        sd = ck["model"]
    elif "state_dict" in ck:
        sd = ck["state_dict"]
    else:
        sd = ck

    # Do not silently ignore missing parameters or shape mismatches.
    result = model.load_state_dict(sd, strict=True)
    print(f"[checkpoint] Strict loading successful: {result}")
    print(f"[checkpoint] Source: {path}")
    print(f"[checkpoint] Source epoch: {ck.get('epoch', 'unknown')}")

    return ck


@torch.no_grad()
def validate(model, loader, device):
    model.eval()

    total_sse = 0.0
    total_pixels = 0

    # Reset Python/NumPy randomness so the validation crop for each
    # image remains identical across epochs.
    random.seed(20261009)
    np.random.seed(20261009)

    for batch in loader:
        jpeg, gt, yq, cq, ql, qc, stats, *_ = batch

        jpeg, gt, yq, cq, ql, qc, stats = [
            x.to(device, non_blocking=True)
            for x in (jpeg, gt, yq, cq, ql, qc, stats)
        ]

        with torch.amp.autocast(
            "cuda", enabled=False
        ):
            pred = model(jpeg, yq, cq, ql, qc, stats)[0]

        pred = pred.float().clamp(0.0, 1.0)
        gt = gt.float()

        total_sse += torch.sum((pred - gt) ** 2).item()
        total_pixels += gt.numel()

    if total_pixels == 0:
        raise RuntimeError("Validation returned zero pixels.")

    mse = total_sse / total_pixels
    psnr = 99.0 if mse == 0 else -10.0 * math.log10(mse)

    return psnr


def save_checkpoint(path, model, epoch, val_psnr, args):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "val_kodak_crop_psnr": val_psnr,
            "base_dim": args.base_dim,
            "source_checkpoint": args.resume,
            "finetune_config": {
                "lr": args.lr,
                "sub_lr_multiplier": args.sub_lr_multiplier,
                "crop": args.crop,
                "grad_accum": args.grad_accum,
                "seed": args.seed,
            },
        },
        path,
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--train_dir", default="data/train_extended")
    ap.add_argument("--val_dir", default="data/val_datasets/Kodak24")
    ap.add_argument(
        "--resume",
        default="checkpoints/v12_qisbr_test_ep004.pth",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--qc_weight", type=float, default=0.01)
    ap.add_argument("--sub_lr_multiplier", type=float, default=5.0)
    ap.add_argument("--base_dim", type=int, default=128)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261009)
    ap.add_argument(
        "--tag",
        default="v12_ft_kodak_lr2e6",
    )

    args = ap.parse_args()

    if args.epochs < 1 or args.grad_accum < 1:
        raise ValueError("epochs and grad_accum must be positive.")

    for path in (args.train_dir, args.val_dir, args.resume):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print("[device]", device)
    if device.type == "cuda":
        print("[GPU]", torch.cuda.get_device_name(0))

    # Random training crops, with QF sampled from the specified range.
    train_ds = RealBitstreamJPEGDataset(
        args.train_dir,
        crop_size=args.crop,
        train=True,
        qf_list=(10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90),
    )

    # Fixed-seed validation crops; qf_override ensures QF10.
    # train=True is intentional here because the current dataset class
    # uses train=False to return complete images instead of crops.
    val_ds = RealBitstreamJPEGDataset(
        args.val_dir,
        crop_size=args.crop,
        train=True,
        qf_list=(10,),
        qf_override=10,
    )

    print("[data] Training images:", len(train_ds))
    print("[data] Validation images:", len(val_ds))

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Training or validation dataset is empty.")

    tr = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    va = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = QAMRNetBitstreamV11(args.base_dim).to(device)
    load_model_strict(model, args.resume)

    print(
        "[model] Parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    # Fresh optimizer: do not restore the previous scheduler or optimizer.
    sub = [
        p for n, p in model.named_parameters()
        if "subbin" in n or "cond" in n
    ]
    sub_ids = {id(p) for p in sub}
    base = [
        p for p in model.parameters()
        if id(p) not in sub_ids
    ]

    if not sub or not base:
        raise RuntimeError(
            f"Unexpected parameter groups: base={len(base)}, sub={len(sub)}"
        )

    opt = torch.optim.AdamW(
        [
            {"params": base, "lr": args.lr},
            {
                "params": sub,
                "lr": args.lr * args.sub_lr_multiplier,
            },
        ],
        weight_decay=1e-4,
    )

    # Fresh cosine schedule for this fine-tuning run.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=args.epochs,
        eta_min=args.lr * 0.05,
    )

    lossfn = JointMetricLoss(metric_scale=5e-4)

    os.makedirs("checkpoints", exist_ok=True)
    out_dir = os.path.join("results", "v12_finetune")
    os.makedirs(out_dir, exist_ok=True)

    latest_path = os.path.join(
        "checkpoints", f"{args.tag}_latest.pth"
    )
    best_path = os.path.join(
        "checkpoints", f"{args.tag}_best.pth"
    )

    # Establish the starting validation score before training.
    initial_psnr = validate(model, va, device)
    print(f"[baseline Kodak crop PSNR] {initial_psnr:.5f} dB")

    best_psnr = initial_psnr
    best_epoch = 0

    save_checkpoint(
        best_path, model, 0, initial_psnr, args
    )

    log_path = os.path.join(out_dir, f"{args.tag}.csv")
    with open(log_path, "w") as f:
        f.write("epoch,mean_loss,kodak_crop_psnr,lr_base,lr_sub\n")

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        start = time.time()
        loss_sum = 0.0
        batches = len(tr)

        for step, batch in enumerate(tr):
            jpeg, gt, yq, cq, ql, qc, stats, *_ = batch

            jpeg, gt, yq, cq, ql, qc, stats = [
                x.to(device, non_blocking=True)
                for x in (jpeg, gt, yq, cq, ql, qc, stats)
            ]

            pred, oy, _, oc, crgb, _ = model(
                jpeg, yq, cq, ql, qc, stats
            )

            loss, parts = lossfn(
                pred, gt, yq, cq, ql, qc, oy, oc, crgb
            )

            qc_loss, qc_y, qc_c = quantization_cell_loss(
                pred, gt, yq, cq, ql, qc
            )
            loss = loss + args.qc_weight * qc_loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {ep}, batch {step}: {loss}"
                )

            # Correct scaling even for the final incomplete accumulation
            # group, without dropping its gradients.
            group_start = (step // args.grad_accum) * args.grad_accum
            group_size = min(
                args.grad_accum, batches - group_start
            )

            (loss / group_size).backward()
            loss_sum += loss.detach().item()

            end_group = (
                (step + 1) % args.grad_accum == 0
                or step + 1 == batches
            )

            if end_group:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)

        sched.step()

        val_psnr = validate(model, va, device)

        mean_loss = loss_sum / max(batches, 1)
        lr_base = opt.param_groups[0]["lr"]
        lr_sub = opt.param_groups[1]["lr"]

        alpha_l = torch.sigmoid(
            model.luma_subbin.alpha_logit
        ).item()
        alpha_c = torch.sigmoid(
            model.chroma_subbin.alpha_logit
        ).item()

        print(
            f"[epoch {ep:02d}/{args.epochs}] "
            f"loss={mean_loss:.6f} "
            f"Kodak_crop_PSNR={val_psnr:.5f} dB "
            f"lr_base={lr_base:.3e} "
            f"lr_sub={lr_sub:.3e} "
            f"alpha_luma={alpha_l:.5f} "
            f"alpha_chroma={alpha_c:.5f} "
            f"time={time.time()-start:.1f}s"
        )

        with open(log_path, "a") as f:
            f.write(
                f"{ep},{mean_loss:.8f},{val_psnr:.8f},"
                f"{lr_base:.8e},{lr_sub:.8e}\n"
            )

        save_checkpoint(
            latest_path, model, ep, val_psnr, args
        )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_epoch = ep
            save_checkpoint(
                best_path, model, ep, val_psnr, args
            )
            print(f"[BEST] Updated: {best_path}")

    print("\n========== FINE-TUNING SUMMARY ==========")
    print(f"Initial Kodak crop PSNR: {initial_psnr:.5f} dB")
    print(f"Best Kodak crop PSNR:    {best_psnr:.5f} dB")
    print(f"Best fine-tune epoch:    {best_epoch}")
    print(f"Best checkpoint:         {best_path}")
    print(f"Training log:            {log_path}")


if __name__ == "__main__":
    main()
