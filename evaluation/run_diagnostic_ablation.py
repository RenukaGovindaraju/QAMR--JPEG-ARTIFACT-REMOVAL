import os
import csv
import json
import time
import hashlib
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_qamr_v12 import QAMRNetBitstreamV11
from dataset_bitstream_libjpeg import RealBitstreamJPEGDataset
from benchmark_ijcn_psnrb_iqa import (
    tiled_forward,
    psnr,
    ycbcr,
    ssim,
)
from psnrb_ijcn import calculate_psnrb


ROOT = os.path.abspath(".")
OUT = os.path.join(ROOT, "ablation")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINTS = {
    "etaexp_best": (
        "checkpoints/v12_etaexp_qc01_20261015_best.pth"
    ),
    "recovered_source": (
        "checkpoints/v12_qisbr_test_ep004_recovered_source.pth"
    ),
}

VARIANTS = [
    "A0_full",
    "A1_no_luma_subbin",
    "A2_no_chroma_subbin",
    "A3_no_both_subbin",
    "A4_no_frequency_contribution",
    "A5_zero_KAN_conditioning",
]


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = ck.get("model", ck.get("state_dict", ck))

    model = QAMRNetBitstreamV11(base_dim=128, kan_intervals=8)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    return model, ck


def make_hooks(model, variant):
    """
    Inference-time interventions.

    These preserve the original architecture and parameters but do not
    represent independently trained ablation models.
    """
    handles = []

    def disable_subbin(module):
        def hook(mod, inputs, outputs):
            xq = inputs[0]
            offset = torch.zeros_like(outputs[1])
            return xq, offset
        handles.append(module.register_forward_hook(hook))

    if variant in ("A1_no_luma_subbin", "A3_no_both_subbin"):
        disable_subbin(model.luma_subbin)

    if variant in ("A2_no_chroma_subbin", "A3_no_both_subbin"):
        disable_subbin(model.chroma_subbin)

    if variant == "A4_no_frequency_contribution":
        def zero_frequency(mod, inputs, output):
            return torch.zeros_like(output)
        handles.append(model.freq_post.register_forward_hook(zero_frequency))

    if variant == "A5_zero_KAN_conditioning":
        def zero_conditioning(mod, inputs, output):
            return torch.zeros_like(output)
        handles.append(model.kan.register_forward_hook(zero_conditioning))

    return handles


def to_uint8(tensor):
    return np.rint(
        tensor.detach()
        .clamp(0, 1)
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255.0
    ).clip(0, 255).astype(np.uint8)


def calculate_metrics(pred, gt):
    """
    Use the existing benchmark's RGB PSNR, Y PSNR, SSIM and PSNR-B
    calculations. Inputs are uint8 RGB images.
    """
    rgb_psnr = psnr(pred, gt)

    pred_y, _, _ = ycbcr(pred)
    gt_y, _, _ = ycbcr(gt)
    y_psnr = psnr(pred_y, gt_y)

    rgb_ssim = ssim(pred, gt)
    psnr_b = calculate_psnrb(gt, pred)

    return {
        "PSNR_RGB": float(rgb_psnr),
        "PSNR_Y": float(y_psnr),
        "SSIM": float(rgb_ssim),
        "PSNR_B_TIP": float(psnr_b),
    }


def save_visual(image_id, jpeg, gt, predictions, image_metrics):
    """
    Create a comparison grid. Each model output has its own metric values.
    """
    names = list(predictions.keys())
    rows = len(names)
    fig, axes = plt.subplots(
        rows, 3,
        figsize=(15, 4.1 * rows),
        squeeze=False,
    )

    for r, name in enumerate(names):
        pred = predictions[name]
        metrics = image_metrics[name]

        axes[r, 0].imshow(jpeg)
        axes[r, 0].set_title("JPEG input")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(pred)
        axes[r, 1].set_title(
            f"{name}\n"
            f"PSNR-RGB {metrics['PSNR_RGB']:.3f} dB | "
            f"PSNR-Y {metrics['PSNR_Y']:.3f} dB\n"
            f"SSIM {metrics['SSIM']:.5f} | "
            f"PSNR-B {metrics['PSNR_B_TIP']:.3f} dB",
            fontsize=9,
        )
        axes[r, 1].axis("off")

        axes[r, 2].imshow(gt)
        axes[r, 2].set_title("Ground truth")
        axes[r, 2].axis("off")

    fig.suptitle(
        f"LIVE1 QF10 — image {image_id}",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])

    path = os.path.join(
        OUT, "visuals", f"live1_qf10_image_{image_id:03d}.png"
    )
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_error_maps(image_id, gt, predictions):
    names = list(predictions.keys())
    fig, axes = plt.subplots(
        1, len(names),
        figsize=(4 * len(names), 4),
        squeeze=False,
    )

    errors = []
    for name in names:
        pred = predictions[name].astype(np.float32)
        target = gt.astype(np.float32)
        errors.append(np.mean(np.abs(pred - target), axis=2))

    vmax = max(float(np.max(e)) for e in errors)
    vmax = max(vmax, 1.0)

    for i, (name, err) in enumerate(zip(names, errors)):
        axes[0, i].imshow(err, cmap="magma", vmin=0, vmax=vmax)
        axes[0, i].set_title(f"{name}\nMean absolute error: {err.mean():.3f}")
        axes[0, i].axis("off")

    fig.suptitle(
        f"Absolute RGB error maps — LIVE1 QF10 image {image_id}\n"
        f"Shared display scale: 0 to {vmax:.2f} intensity levels"
    )
    fig.tight_layout()

    path = os.path.join(
        OUT, "visuals", f"live1_qf10_error_maps_{image_id:03d}.png"
    )
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_images", type=int, default=0,
                        help="0 means all LIVE1 images")
    parser.add_argument("--tile_size", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--visual_images", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "visuals"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)

    print("=" * 78)
    print("QAMR DIAGNOSTIC ABLATION — LIVE1 QF10")
    print("Device:", DEVICE)
    print("Tile size:", args.tile_size, "Overlap:", args.overlap)
    print("Variants:", VARIANTS)
    print("=" * 78)

    dataset = RealBitstreamJPEGDataset(
        os.path.join(ROOT, "data/val_datasets/LIVE1"),
        128,
        False,
        (10,),
        qf_override=10,
    )

    n = len(dataset)
    if args.max_images > 0:
        n = min(n, args.max_images)

    print("Images:", n)

    metadata = {
        "dataset": "LIVE1",
        "QF": 10,
        "device": str(DEVICE),
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "checkpoint_metadata": {},
        "variants": VARIANTS,
        "interpretation": (
            "Inference-time diagnostic ablations. These are not "
            "independently trained ablation models."
        ),
    }

    models = {}
    checkpoint_info = {}

    for name, path in CHECKPOINTS.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        print(f"\nLoading checkpoint: {name}: {path}")
        model, ck = load_model(path)
        models[name] = model

        checkpoint_info[name] = {
            "path": path,
            "sha256": checkpoint_sha256(path),
            "epoch": ck.get("epoch"),
            "val_kodak_crop_psnr": ck.get("val_kodak_crop_psnr"),
            "source_checkpoint": ck.get("source_checkpoint"),
            "base_dim": ck.get("base_dim", 128),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        print(checkpoint_info[name])

    metadata["checkpoint_metadata"] = checkpoint_info
    metadata_path = os.path.join(
        OUT, "results", "diagnostic_ablation_config.json"
    )
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    rows = []
    start_all = time.time()

    for idx in range(n):
        sample = dataset[idx]
        jpeg_t, gt_t, yq, cq, ql, qc, stats, qf, path, orig_shape = sample

        jpeg = jpeg_t.unsqueeze(0).to(DEVICE)
        gt = gt_t.unsqueeze(0).to(DEVICE)
        yq = yq.unsqueeze(0).to(DEVICE)
        cq = cq.unsqueeze(0).to(DEVICE)
        ql = ql.unsqueeze(0).to(DEVICE)
        qc = qc.unsqueeze(0).to(DEVICE)
        stats = stats.unsqueeze(0).to(DEVICE)

        jpeg_u8 = to_uint8(jpeg_t)
        gt_u8 = to_uint8(gt_t)

        print(f"\n[{idx + 1}/{n}] {path}")

        all_predictions = {}
        all_metrics = {}

        for checkpoint_name, model in models.items():
            for variant in VARIANTS:
                handles = make_hooks(model, variant)
                t0 = time.time()

                try:
                    with torch.inference_mode():
                        pred = tiled_forward(
                            model,
                            jpeg, yq, cq, ql, qc, stats,
                            tile_size=args.tile_size,
                            overlap=args.overlap,
                        )
                finally:
                    for handle in handles:
                        handle.remove()

                elapsed = time.time() - t0
                pred_u8 = to_uint8(pred[0])
                metrics = calculate_metrics(pred_u8, gt_u8)

                row = {
                    "checkpoint": checkpoint_name,
                    "variant": variant,
                    "dataset": "LIVE1",
                    "QF": 10,
                    "image_index": idx + 1,
                    "image_path": str(path),
                    "inference_seconds": elapsed,
                    **metrics,
                }
                rows.append(row)

                print(
                    f"  {checkpoint_name:16s} {variant:29s} "
                    f"RGB={metrics['PSNR_RGB']:.4f} "
                    f"Y={metrics['PSNR_Y']:.4f} "
                    f"SSIM={metrics['SSIM']:.5f} "
                    f"PSNR-B={metrics['PSNR_B_TIP']:.4f} "
                    f"time={elapsed:.2f}s"
                )

                # Keep etaexp outputs for visual comparison.
                if checkpoint_name == "etaexp_best":
                    all_predictions[variant] = pred_u8
                    all_metrics[variant] = metrics

                del pred, pred_u8

        if idx < args.visual_images:
            save_visual(
                idx + 1, jpeg_u8, gt_u8,
                all_predictions, all_metrics,
            )
            save_error_maps(idx + 1, gt_u8, all_predictions)

        del jpeg, gt, yq, cq, ql, qc, stats

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    per_image = pd.DataFrame(rows)
    per_csv = os.path.join(
        OUT, "tables", "diagnostic_ablation_per_image.csv"
    )
    per_image.to_csv(per_csv, index=False)

    metric_cols = [
        "PSNR_RGB", "PSNR_Y", "SSIM", "PSNR_B_TIP",
        "inference_seconds",
    ]

    summary = (
        per_image.groupby(["checkpoint", "variant"])[metric_cols]
        .agg(["mean", "std"])
    )
    summary.columns = [
        f"{metric}_{stat}" for metric, stat in summary.columns
    ]
    summary = summary.reset_index()

    # Difference from the full model for the same checkpoint.
    for metric in ["PSNR_RGB", "PSNR_Y", "SSIM", "PSNR_B_TIP"]:
        mean_col = f"{metric}_mean"
        summary[f"{metric}_delta_vs_full"] = np.nan

        for checkpoint_name in CHECKPOINTS:
            mask = summary["checkpoint"] == checkpoint_name
            full = summary.loc[
                mask & (summary["variant"] == "A0_full"), mean_col
            ]
            if len(full) == 1:
                full_value = float(full.iloc[0])
                summary.loc[mask, f"{metric}_delta_vs_full"] = (
                    summary.loc[mask, mean_col] - full_value
                )

    summary_csv = os.path.join(
        OUT, "tables", "diagnostic_ablation_summary.csv"
    )
    summary.to_csv(summary_csv, index=False)

    xlsx_path = os.path.join(
        OUT, "tables", "diagnostic_ablation_results.xlsx"
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        per_image.to_excel(writer, sheet_name="Per-image", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(checkpoint_info).T.reset_index(
            names="checkpoint"
        ).to_excel(writer, sheet_name="Checkpoints", index=False)

    # Publication-ready mean-metric plots for the etaexp checkpoint.
    eta = summary[summary["checkpoint"] == "etaexp_best"].copy()

    for metric, ylabel, title in [
        ("PSNR_RGB_mean", "PSNR-RGB (dB)", "PSNR-RGB by diagnostic variant"),
        ("PSNR_Y_mean", "PSNR-Y (dB)", "PSNR-Y by diagnostic variant"),
        ("SSIM_mean", "SSIM", "SSIM by diagnostic variant"),
        ("PSNR_B_TIP_mean", "PSNR-B (dB)", "PSNR-B by diagnostic variant"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        ax.bar(eta["variant"], eta[metric])
        ax.set_ylabel(ylabel)
        ax.set_title(title + " — LIVE1 QF10")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            os.path.join(OUT, "figures", f"{metric}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

    elapsed_all = time.time() - start_all
    with open(
        os.path.join(OUT, "results", "diagnostic_ablation_run.json"), "w"
    ) as f:
        json.dump({
            "metadata": metadata,
            "num_images": n,
            "num_evaluations": len(rows),
            "total_elapsed_seconds": elapsed_all,
            "per_image_csv": per_csv,
            "summary_csv": summary_csv,
            "xlsx": xlsx_path,
        }, f, indent=2)

    print("\n" + "=" * 78)
    print("DIAGNOSTIC ABLATION COMPLETE")
    print("Evaluations:", len(rows))
    print(f"Elapsed: {elapsed_all / 60:.1f} minutes")
    print("Per-image CSV:", per_csv)
    print("Summary CSV:", summary_csv)
    print("Excel:", xlsx_path)
    print("Figures:", os.path.join(OUT, "figures"))
    print("Visuals:", os.path.join(OUT, "visuals"))
    print("=" * 78)


if __name__ == "__main__":
    main()
