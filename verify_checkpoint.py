#!/usr/bin/env python3

import argparse
import hashlib
from pathlib import Path

import torch

from model_qamr_v12 import QAMRNetBitstreamV11

EXPECTED_SHA256 = (
    "9e502437a6942a153456833baaf54188d"
    "37f629f7f75b1894fd750a467183726"
)

EXPECTED_PARAMS = 46621525


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Verify the evaluated QAMR checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    path = args.checkpoint.expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    actual_hash = sha256(path)

    print("=" * 60)
    print("QAMR CHECKPOINT VERIFICATION")
    print("=" * 60)
    print("Checkpoint:", path.name)
    print("SHA256:", actual_hash)

    if actual_hash != EXPECTED_SHA256:
        raise RuntimeError("Checkpoint SHA256 mismatch.")

    print("SHA256 VERIFIED")

    model = QAMRNetBitstreamV11(128)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    state = checkpoint.get(
        "model",
        checkpoint.get("state_dict", checkpoint)
    )

    model.load_state_dict(state, strict=True)

    print("STRICT CHECKPOINT LOAD PASSED")

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Parameters:", f"{parameters:,}")

    if parameters != EXPECTED_PARAMS:
        raise RuntimeError("Parameter count mismatch.")

    model.eval()

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Checkpoint size MiB:",
          round(path.stat().st_size / 1024**2, 2))

    print("=" * 60)
    print("ALL CHECKPOINT CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
