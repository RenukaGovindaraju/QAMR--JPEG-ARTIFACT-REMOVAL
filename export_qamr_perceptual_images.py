import os
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import benchmark_ijcn_psnrb as bench
from dataset_bitstream_libjpeg import RealBitstreamJPEGDataset


def to_uint8_rgb(tensor):
    """Convert a [C,H,W] model/reference tensor to rounded RGB uint8."""
    return (
        np.rint(
            tensor.detach()
            .permute(1, 2, 0)
            .cpu()
            .numpy() * 255.0
        )
        .clip(0, 255)
        .astype(np.uint8)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="checkpoints/v12_qc01_test_20261012_fixed_latest.pth",
    )
    parser.add_argument("--base_dim", type=int, default=128)
    parser.add_argument("--data_root", default="data/val_datasets")
    parser.add_argument("--benches", default="LIVE1,Urban100")
    parser.add_argument("--qfs", default="5,10")
    parser.add_argument("--tile_size", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument(
        "--out_root",
        default="paper_results/perceptual",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Checkpoint:", args.ckpt)
    print("Tile size:", args.tile_size)
    print("Overlap:", args.overlap)

    model = bench.QAMRNetBitstreamV11(args.base_dim).to(device)

    checkpoint = torch.load(
        args.ckpt,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint.get(
        "model",
        checkpoint.get("state_dict", checkpoint),
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Strict checkpoint load: OK")

    output_root = Path(args.out_root)
    restored_root = output_root / "restored"
    reference_root = output_root / "references"

    total_saved = 0

    for dataset_name in [
        x.strip() for x in args.benches.split(",") if x.strip()
    ]:
        dataset_dir = os.path.join(args.data_root, dataset_name)

        for qf in [int(x.strip()) for x in args.qfs.split(",")]:
            print(f"\n===== {dataset_name} QF{qf} =====")

            ds = RealBitstreamJPEGDataset(
                dataset_dir,
                128,
                False,
                (qf,),
                qf_override=qf,
                preserve_full=True,
            )
            loader = DataLoader(
                ds,
                batch_size=1,
                shuffle=False,
                num_workers=0,
            )

            restored_dir = restored_root / dataset_name / f"QF{qf}"
            reference_dir = reference_root / dataset_name / f"QF{qf}"
            restored_dir.mkdir(parents=True, exist_ok=True)
            reference_dir.mkdir(parents=True, exist_ok=True)

            with torch.no_grad():
                for idx, batch in enumerate(loader):
                    (
                        jpeg, gt, yq, cq, ql, qc, stats,
                        qf_batch, source_paths, orig_shapes,
                    ) = batch

                    jpeg, gt, yq, cq, ql, qc, stats = [
                        x.to(device, non_blocking=True)
                        for x in (jpeg, gt, yq, cq, ql, qc, stats)
                    ]

                    prediction = bench.tiled_forward(
                        model,
                        jpeg,
                        yq,
                        cq,
                        ql,
                        qc,
                        stats,
                        tile_size=args.tile_size,
                        overlap=args.overlap,
                    )

                    restored_rgb = to_uint8_rgb(prediction[0])
                    reference_rgb = to_uint8_rgb(gt[0])

                    # Recover original dimensions from default DataLoader collation.
                    if not isinstance(orig_shapes, (tuple, list)) or len(orig_shapes) != 2:
                        raise RuntimeError(
                            f"Unexpected orig_shapes: {orig_shapes!r}"
                        )

                    orig_h = int(orig_shapes[0][0])
                    orig_w = int(orig_shapes[1][0])

                    # Crop padding; never resize restored images or references.
                    if (
                        restored_rgb.shape[:2] != reference_rgb.shape[:2]
                        or restored_rgb.shape[0] < orig_h
                        or restored_rgb.shape[1] < orig_w
                    ):
                        raise RuntimeError(
                            f"Shape mismatch: restored={restored_rgb.shape}, "
                            f"reference={reference_rgb.shape}, "
                            f"original={(orig_h, orig_w)}"
                        )

                    restored_rgb = restored_rgb[:orig_h, :orig_w]
                    reference_rgb = reference_rgb[:orig_h, :orig_w]

                    if restored_rgb.shape != reference_rgb.shape:
                        raise RuntimeError(
                            f"Final shape mismatch: restored={restored_rgb.shape}, "
                            f"reference={reference_rgb.shape}"
                        )

                    source_path = source_paths[0]
                    relative_path = os.path.relpath(
                        source_path, dataset_dir
                    )
                    output_relative = Path(relative_path).with_suffix(".png")

                    restored_path = restored_dir / output_relative
                    reference_path = reference_dir / output_relative

                    restored_path.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    reference_path.parent.mkdir(
                        parents=True, exist_ok=True
                    )

                    Image.fromarray(restored_rgb, mode="RGB").save(
                        restored_path
                    )
                    Image.fromarray(reference_rgb, mode="RGB").save(
                        reference_path
                    )

                    total_saved += 1

                    if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(ds):
                        print(
                            f"[{idx + 1}/{len(ds)}] "
                            f"{output_relative}"
                        )

                    del (
                        jpeg, gt, yq, cq, ql, qc, stats,
                        prediction, restored_rgb, reference_rgb,
                    )

            print("Images saved:", len(ds))

            del loader, ds
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\nEXPORT COMPLETE")
    print("Total restored/reference pairs:", total_saved)
    print("Restored images:", restored_root)
    print("Reference images:", reference_root)


if __name__ == "__main__":
    main()
