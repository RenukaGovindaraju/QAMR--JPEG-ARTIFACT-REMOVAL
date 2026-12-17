#!/usr/bin/env python3

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, JpegImagePlugin

from model_qamr_v12 import QAMRNetBitstreamV11
from dataset_bitstream_libjpeg import read_jpeg_bitstream
from benchmark_qamr_recheck import tiled_forward
from verify_checkpoint import sha256, EXPECTED_SHA256


def main():
    parser = argparse.ArgumentParser(
        description="QAMR color JPEG artifact removal."
    )

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--qf", type=int, required=True)
    parser.add_argument("--tile", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)

    args = parser.parse_args()

    if not 1 <= args.qf <= 100:
        parser.error("QF must be between 1 and 100.")

    if args.tile % 16 or args.overlap % 16:
        parser.error("Tile and overlap must be multiples of 16.")

    if args.tile <= args.overlap or args.overlap < 0:
        parser.error("Invalid tile overlap.")

    if args.output.suffix.lower() != ".png":
        parser.error("Output must be a lossless PNG.")

    if sha256(args.checkpoint) != EXPECTED_SHA256:
        raise RuntimeError("Checkpoint checksum mismatch.")

    with Image.open(args.input) as image:
        if image.format != "JPEG" or image.mode != "RGB":
            raise ValueError("A color JPEG input is required.")

        if JpegImagePlugin.get_sampling(image) != 2:
            raise ValueError("The evaluated model requires 4:2:0 JPEG.")

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR)

    if bgr is None:
        raise ValueError("Unable to decode input JPEG.")

    height, width = bgr.shape[:2]

    if height % 16 or width % 16:
        raise ValueError(
            "This initial reproduction interface requires "
            "JPEG dimensions divisible by 16. "
            "The input will not be silently recompressed."
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = QAMRNetBitstreamV11(128)

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False
    )

    state = checkpoint.get(
        "model",
        checkpoint.get("state_dict", checkpoint)
    )

    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    x = torch.from_numpy(
        rgb.transpose(2, 0, 1).copy()
    ).float().unsqueeze(0).to(device) / 255.0

    ql, qc, yq, cq = read_jpeg_bitstream(str(args.input))

    yq = torch.from_numpy(yq).float()

    stats = torch.zeros(10, dtype=torch.float32)
    stats[0] = args.qf / 100.0
    stats[1] = yq[:1].abs().mean() / 1000.0
    stats[2] = yq[1:].abs().mean() / 50.0

    inputs = (
        yq,
        torch.from_numpy(cq).float(),
        torch.from_numpy(ql).float(),
        torch.from_numpy(qc).float(),
        stats
    )

    tensors = [
        value.unsqueeze(0).to(device)
        for value in inputs
    ]

    with torch.inference_mode():
        prediction = tiled_forward(
            model,
            x,
            *tensors,
            tile_size=args.tile,
            overlap=args.overlap
        )

    if tuple(prediction.shape) != (1, 3, height, width):
        raise RuntimeError(
            f"Unexpected output shape: {prediction.shape}"
        )

    if not torch.isfinite(prediction).all():
        raise RuntimeError("Nonfinite restoration output.")

    prediction = (
        prediction[0]
        .clamp(0, 1)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    output = np.rint(
        prediction * 255
    ).astype(np.uint8)

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    Image.fromarray(output).save(args.output)

    print("QAMR RESTORATION COMPLETE")
    print("Device:", device)
    print("Input:", args.input)
    print("Quality factor:", args.qf)
    print("Resolution:", width, "x", height)
    print("Output:", args.output)


if __name__ == "__main__":
    main()
