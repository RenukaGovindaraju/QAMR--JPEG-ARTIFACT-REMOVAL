import os
import argparse
import json
import time
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset_bitstream_libjpeg import RealBitstreamJPEGDataset
from model_qamr_v12 import QAMRNetBitstreamV11



def psnr(a, b):
    mse = np.mean(
        (a.astype(np.float64) - b.astype(np.float64)) ** 2
    )
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def ycbcr(a):
    r, g, b = [
        a[..., i].astype(np.float64)
        for i in range(3)
    ]

    return (
        .299 * r + .587 * g + .114 * b,
        -.168736 * r - .331264 * g + .5 * b + 128,
        .5 * r - .418688 * g - .081312 * b + 128
    )


def ssim(a, b):
    """Match IJCN utils_image.py calculate_ssim for uint8 RGB images."""
    import cv2

    if a.shape != b.shape:
        raise ValueError("Input images must have the same dimensions.")

    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB images.")

    scores = []

    for c in range(3):
        img1 = a[..., c].astype(np.float64)
        img2 = b[..., c].astype(np.float64)

        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())

        mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = (
            cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5]
            - mu1_sq
        )
        sigma2_sq = (
            cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5]
            - mu2_sq
        )
        sigma12 = (
            cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5]
            - mu1_mu2
        )

        ssim_map = (
            (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        ) / (
            (mu1_sq + mu2_sq + C1)
            * (sigma1_sq + sigma2_sq + C2)
        )

        scores.append(ssim_map.mean())

    return float(np.mean(scores))

def tile_starts(length, tile, overlap):
    if tile >= length:
        return [0]

    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))

    last = length - tile

    if starts[-1] != last:
        starts.append(last)

    return starts


def hann_window(h, w, device):
    """
    Smooth overlap-add window.

    Small positive floor prevents zero-weight pixels at boundaries.
    """
    wy = torch.hann_window(
        h,
        periodic=False,
        device=device,
        dtype=torch.float32
    )

    wx = torch.hann_window(
        w,
        periodic=False,
        device=device,
        dtype=torch.float32
    )

    win = wy[:, None] * wx[None, :]

    return win.clamp_min(1e-3)


@torch.no_grad()
def tiled_forward(
    model,
    jpeg,
    yq,
    cq,
    ql,
    qc,
    st,
    tile_size=256,
    overlap=64
):
    """
    Exact-model tiled inference.

    RGB tile:
        tile_size x tile_size

    Y coefficient tile:
        tile_size/8

    Chroma coefficient tile:
        tile_size/16

    The JPEG model itself is unchanged.
    Only inference is spatially partitioned.
    """

    B, C, H, W = jpeg.shape

    assert B == 1, "Benchmark tiled_forward currently expects batch_size=1"
    assert C == 3

    # JPEG block geometry.
    assert H % 16 == 0, f"H={H} is not divisible by 16"
    assert W % 16 == 0, f"W={W} is not divisible by 16"

    # Make tile geometry JPEG-compatible.
    tile_size = int(tile_size)

    tile_size = max(16, (tile_size // 16) * 16)

    overlap = int(overlap)
    overlap = max(16, (overlap // 16) * 16)

    if overlap >= tile_size:
        overlap = tile_size // 4
        overlap = max(16, (overlap // 16) * 16)

    tile_h, tile_w = min(tile_size, H), min(tile_size, W)
    out = torch.zeros_like(jpeg)
    weight = torch.zeros_like(jpeg[:, :1])
    win = hann_window(tile_h, tile_w, jpeg.device).to(jpeg.dtype)

    ys = tile_starts(H, tile_h, overlap)
    xs = tile_starts(W, tile_w, overlap)

    for y0 in ys:
        y1 = y0 + tile_h
        for x0 in xs:
            x1 = x0 + tile_w

            # ------------------------------------------------------------
            # RGB / JPEG image tile
            # ------------------------------------------------------------
            jpeg_t = jpeg[:, :, y0:y1, x0:x1]

            # ------------------------------------------------------------
            # Y JPEG coefficient tile
            #
            # yq spatial resolution = RGB / 8
            # ------------------------------------------------------------
            yq_y0 = y0 // 8
            yq_y1 = y1 // 8

            yq_x0 = x0 // 8
            yq_x1 = x1 // 8

            yq_t = yq[:, :, yq_y0:yq_y1, yq_x0:yq_x1]

            # ------------------------------------------------------------
            # CbCr JPEG coefficient tile
            #
            # cq spatial resolution = RGB / 16
            # ------------------------------------------------------------
            cq_y0 = y0 // 16
            cq_y1 = y1 // 16

            cq_x0 = x0 // 16
            cq_x1 = x1 // 16

            cq_t = cq[:, :, cq_y0:cq_y1, cq_x0:cq_x1]

            # ------------------------------------------------------------
            # Forward exact V11 model.
            #
            # ql, qc and st are global conditioning tensors and are
            # intentionally NOT cropped.
            # ------------------------------------------------------------
            p_t = model(
                jpeg_t,
                yq_t,
                cq_t,
                ql,
                qc,
                st
            )[0].clamp(0, 1)

            # ------------------------------------------------------------
            # Overlap-add
            # ------------------------------------------------------------
            out[
                :,
                :,
                y0:y1,
                x0:x1
            ] += p_t * win[None, None, :, :]

            weight[
                :,
                :,
                y0:y1,
                x0:x1
            ] += win[None, None, :, :]

            del (
                jpeg_t,
                yq_t,
                cq_t,
                p_t
            )

            # Explicitly release temporary CUDA allocations.
            if jpeg.is_cuda:
                torch.cuda.empty_cache()

    out = out / weight.clamp_min(1e-6)

    return out


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--ckpt",
        required=True
    )

    ap.add_argument(
        "--base_dim",
        type=int,
        default=128
    )

    ap.add_argument(
        "--benches",
        default="LIVE1"
    )

    ap.add_argument(
        "--qfs",
        default="10,20,30,40"
    )

    ap.add_argument(
        "--data_root",
        default="data/val_datasets"
    )

    ap.add_argument(
        "--out",
        default="benchmark.json"
    )

    ap.add_argument(
        "--tile_size",
        type=int,
        default=256
    )

    ap.add_argument(
        "--overlap",
        type=int,
        default=64
    )

    ap.add_argument("--preserve-full", action="store_true",
                    help="Edge-pad before JPEG encoding; score original pixels only.")
    ap.add_argument("--psnrb", choices=("skip", "ijcn"), default="skip",
                    help="Use the original module only if it is available.")
    args = ap.parse_args()
    compute_psnrb = None
    if args.psnrb == "ijcn":
        from psnrb_ijcn import calculate_psnrb as compute_psnrb

    dev = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 80)
    print("QAMR V11 TILED BENCHMARK")
    print("=" * 80)
    print("device     :", dev)
    print("tile_size  :", args.tile_size)
    print("overlap    :", args.overlap)
    print("checkpoint :", args.ckpt)
    print("=" * 80)

    model = QAMRNetBitstreamV11(
        args.base_dim
    ).to(dev)

    ck = torch.load(
        args.ckpt,
        map_location="cpu",
        weights_only=False
    )

    sd = ck.get(
        "model",
        ck.get("state_dict", ck)
    )

    model.load_state_dict(
        sd,
        strict=True
    )

    model.eval()

    print("STRICT CHECKPOINT LOAD: OK")
    print(
        "parameters:",
        sum(p.numel() for p in model.parameters())
    )
    print("=" * 80)

    res = {}

    for name in args.benches.split(","):

        name = name.strip()

        if not name:
            continue

        res[name] = {}

        for qf in map(
            int,
            args.qfs.split(",")
        ):

            print()
            print(
                f"===== {name} QF {qf} ====="
            )

            ds = RealBitstreamJPEGDataset(
                os.path.join(
                    args.data_root,
                    name
                ),
                128,
                False,
                (qf,),
                qf_override=qf,
                preserve_full=args.preserve_full
            )

            dl = DataLoader(
                ds,
                batch_size=1,
                shuffle=False
            )

            A = []
            Y = []
            S = []
            B = []

            t0 = time.time()

            with torch.no_grad():

                for idx, batch in enumerate(dl):

                    (
                        jpeg,
                        gt,
                        yq,
                        cq,
                        ql,
                        qc,
                        st,
                        _, _, original_shape
                    ) = batch

                    (
                        jpeg,
                        gt,
                        yq,
                        cq,
                        ql,
                        qc,
                        st
                    ) = [
                        z.to(
                            dev,
                            non_blocking=True
                        )
                        for z in (
                            jpeg,
                            gt,
                            yq,
                            cq,
                            ql,
                            qc,
                            st
                        )
                    ]

                    p = tiled_forward(
                        model,
                        jpeg,
                        yq,
                        cq,
                        ql,
                        qc,
                        st,
                        tile_size=args.tile_size,
                        overlap=args.overlap
                    )

                    if args.preserve_full:
                        height, width = (int(axis.item()) for axis in original_shape)
                        p = p[..., :height, :width]
                        gt = gt[..., :height, :width]

                    pu8 = np.rint(
                        p[0]
                        .permute(1, 2, 0)
                        .cpu()
                        .numpy()
                        * 255
                    ).clip(
                        0,
                        255
                    ).astype(
                        np.uint8
                    )

                    gu8 = np.rint(
                        gt[0]
                        .permute(1, 2, 0)
                        .cpu()
                        .numpy()
                        * 255
                    ).clip(
                        0,
                        255
                    ).astype(
                        np.uint8
                    )

                    py, _, _ = ycbcr(pu8)
                    gy, _, _ = ycbcr(gu8)

                    rgb_psnr = psnr(
                        pu8,
                        gu8
                    )

                    y_psnr = psnr(
                        py,
                        gy
                    )

                    rgb_ssim = ssim(
                        pu8,
                        gu8
                    )

                    psnr_b = compute_psnrb(gu8, pu8) if compute_psnrb else None

                    A.append(rgb_psnr)
                    Y.append(y_psnr)
                    S.append(rgb_ssim)
                    if psnr_b is not None:
                        B.append(psnr_b)

                    print(
                        f"[{idx + 1:3d}/{len(ds):3d}] "
                        f"PSNR={rgb_psnr:.4f} "
                        f"Y={y_psnr:.4f} "
                        f"SSIM={rgb_ssim:.6f} "
                        + (f"PSNR-B={psnr_b:.4f}" if B else "PSNR-B=skipped")
                    )

                    del (
                        jpeg,
                        gt,
                        yq,
                        cq,
                        ql,
                        qc,
                        st,
                        p,
                        pu8,
                        gu8
                    )

                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

            elapsed = time.time() - t0

            res[name][str(qf)] = {
                "PSNR_RGB": float(
                    np.mean(A)
                ),
                "PSNR_Y": float(
                    np.mean(Y)
                ),
                "SSIM": float(
                    np.mean(S)
                ),
                "PSNR_B_TIP": float(np.mean(B)) if B else None,
                "psnrb_module": "psnrb_ijcn" if B else None,
                "preserve_full": args.preserve_full,
                "seconds": elapsed,
                "tile_size": args.tile_size,
                "overlap": args.overlap
            }

            print()
            print(
                f"{name} QF {qf}"
            )
            print(
                f"PSNR-RGB : {np.mean(A):.6f}"
            )
            print(
                f"PSNR-Y   : {np.mean(Y):.6f}"
            )
            print(
                f"SSIM     : {np.mean(S):.6f}"
            )
            print(
                f"PSNR-B   : {np.mean(B):.6f}" if B else "PSNR-B   : skipped"
            )
            print(
                f"Time     : {elapsed:.1f}s"
            )

    with open(
        args.out,
        "w"
    ) as f:
        json.dump(
            res,
            f,
            indent=2
        )

    print()
    print("=" * 80)
    print("BENCHMARK COMPLETE")
    print("=" * 80)
    print("saved:", args.out)


if __name__ == "__main__":
    main()
