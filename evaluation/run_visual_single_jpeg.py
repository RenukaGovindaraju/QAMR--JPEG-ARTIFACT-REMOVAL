#!/usr/bin/env python3
"""Evaluate local QAMR/FBCNN/JDEC/EARN weights on shared single JPEG files.

Example, after copying this file to ~/jpeg_artifact/pro:
    python -u run_visual_single_jpeg.py

The default is three selected LIVE1 images at QF10. Use --images all for LIVE1.
Existing repositories, weights and the QAMR evaluator are required. No weights
are downloaded. Baselines run in separate processes to isolate their imports.
"""

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

import numpy as np
from PIL import Image


METHODS = ("FBCNN", "JDEC", "EARN", "QAMR")
LABELS = ("Reference", "JPEG", *METHODS)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def save_rgb(path, image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected uint8 RGB for {path}, got {image.shape}/{image.dtype}")
    pending = path.with_suffix(".pending.png")
    Image.fromarray(image).save(pending)
    pending.replace(path)


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def source_images(data, selection):
    extensions = {".bmp", ".png", ".jpg", ".jpeg"}
    files = sorted(p for p in data.rglob("*") if p.suffix.lower() in extensions)
    by_stem = {}
    for path in files:
        if path.stem in by_stem:
            raise ValueError(f"Duplicate image stem in source dataset: {path.stem}")
        by_stem[path.stem] = path
    if selection == "all":
        if not files:
            raise ValueError(f"No images under {data}")
        return files
    names = [Path(name.strip()).stem for name in selection.split(",")]
    if len(set(names)) != len(names) or not all(name in by_stem for name in names):
        raise ValueError(f"Missing or duplicate requested filenames: {names}. Source: {data}")
    return [by_stem[name] for name in names]


def prepare(args):
    import cv2
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Activate jpeg_restoration. This JDEC implementation requires CUDA.")
    paths = {
        "qamr": args.ckpt,
        "fbcnn": args.baselines / "FBCNN/model_zoo/fbcnn_color.pth",
        "jdec": args.baselines / "JDEC/jdec.pth",
        "earn": args.baselines / "EARN/model_RGB.pth",
        "evaluator": args.pro / "benchmark_qamr_recheck.py",
        "dataset": args.pro / "dataset_bitstream_libjpeg.py",
        "qamr_model": args.pro / "model_qamr_v12.py",
        "earn_network": args.baselines / "EARN/Network.py",
        "fbcnn_network": args.baselines / "FBCNN/models/network_fbcnn.py",
        "jdec_model": args.baselines / "JDEC/models/JDEC.py",
        "jdec_encoder": args.baselines / "JDEC/models/swinirv2.py",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    files = source_images(args.data, args.images)
    args.out.mkdir(parents=True, exist_ok=False)
    for name in (*LABELS, "input_jpeg", "logs"):
        (args.out / name).mkdir()
    manifest = {
        "dataset": str(args.data), "qf": args.qf,
        "sample_scope": "all source images" if args.images == "all" else "selected images only",
        "preprocessing": "OpenCV color JPEG, bottom/right edge pad to 16 BEFORE encoding; score original extent",
        "quantization": "all predictions clamped and rounded to uint8 RGB before scoring",
        "fbcnn_mode": "blind", "earn_stage": 3,
        "qamr_tile": 192, "qamr_overlap": 32,
        "jdec_padding": "edge pad coefficient grids to luma multiples of 14; matching chroma grid",
        "opencv": cv2.__version__, "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "sources": {key: {"path": str(path), "sha256": digest(path)} for key, path in paths.items()},
        "images": [],
    }
    for path in files:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read {path}")
        height, width = bgr.shape[:2]
        padded = cv2.copyMakeBorder(
            bgr, 0, (-height) % 16, 0, (-width) % 16, cv2.BORDER_REPLICATE
        )
        name = path.stem
        jpeg_path = args.out / "input_jpeg" / f"{name}.jpg"
        if not cv2.imwrite(str(jpeg_path), padded, [cv2.IMWRITE_JPEG_QUALITY, args.qf]):
            raise OSError(f"JPEG write failed: {jpeg_path}")
        decoded = cv2.imread(str(jpeg_path), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"JPEG decode failed: {jpeg_path}")
        save_rgb(args.out / "Reference" / f"{name}.png", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        save_rgb(args.out / "JPEG" / f"{name}.png",
                 cv2.cvtColor(decoded[:height, :width], cv2.COLOR_BGR2RGB))
        manifest["images"].append({
            "name": name, "source": str(path), "source_sha256": digest(path),
            "height": height, "width": width, "jpeg_sha256": digest(jpeg_path),
        })
    factory_source = args.baselines / "JDEC/infer_jdec_qf10.py"
    if factory_source.is_file():
        manifest["jdec_local_factory"] = {"path": str(factory_source), "sha256": digest(factory_source)}
    write_json(args.out / "manifest.json", manifest)
    print(f"Prepared {len(files)} shared QF{args.qf} JPEGs in {args.out}", flush=True)


def load_jdec(repo, device):
    import torch
    import models
    import models.models as registry
    from models.swinirv2 import SwinTransformerV2_Ycbcr_ir_2

    checkpoint = torch.load(repo / "jdec.pth", map_location="cpu", weights_only=False)
    spec = checkpoint["model"]
    # Reuse only the factory definition from the user's existing working loader.
    # No top-level inference, JPEG creation, output code or path setting is executed.
    local_runner = repo / "infer_jdec_qf10.py"
    if local_runner.is_file():
        tree = ast.parse(local_runner.read_text())
        definitions = [node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "jdec_encoder"]
        if definitions:
            namespace = {"device": device,
                         "SwinTransformerV2_Ycbcr_ir_2": SwinTransformerV2_Ycbcr_ir_2}
            module = ast.Module(body=definitions, type_ignores=[])
            exec(compile(module, str(local_runner), "exec"), namespace)
            encoder_name = spec["args"]["encoder_spec"]["name"]
            registry.models[encoder_name] = namespace["jdec_encoder"]
    model = models.make(spec, load_sd=True).to(device).eval()
    return model


def pad_jdec(y, c):
    if y.ndim != 5 or c.ndim != 5 or y.shape[0] != 1 or c.shape[0] != 2:
        raise ValueError(f"Unexpected coefficient shapes Y={y.shape}, C={c.shape}")
    yh, yw = y.shape[1:3]
    ch, cw = c.shape[1:3]
    if (yh, yw) != (2 * ch, 2 * cw):
        raise ValueError(f"Expected 4:2:0 coefficients. Y={y.shape}, C={c.shape}")
    target_h = ((yh + 13) // 14) * 14
    target_w = ((yw + 13) // 14) * 14
    y = np.pad(y, ((0, 0), (0, target_h - yh), (0, target_w - yw), (0, 0), (0, 0)), mode="edge")
    c = np.pad(c, ((0, 0), (0, target_h // 2 - ch), (0, target_w // 2 - cw), (0, 0), (0, 0)), mode="edge")
    return y, c


def run_worker(args):
    import torch

    device = torch.device("cuda")
    method = args.worker
    if method == "QAMR":
        repo = args.pro
    else:
        repo = args.baselines / method
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    if method == "FBCNN":
        from models.network_fbcnn import FBCNN
        model = FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R")
        model.load_state_dict(torch.load(repo / "model_zoo/fbcnn_color.pth", map_location="cpu", weights_only=True), strict=True)
    elif method == "EARN":
        import Network
        model = torch.load(repo / "model_RGB.pth", map_location="cpu", weights_only=False)
        if not isinstance(model, torch.nn.Module):
            state = model.get("state_dict", model)
            model = Network.ARNet_3S_2N()
            model.load_state_dict(state, strict=True)
    elif method == "JDEC":
        import dct_manip as dm
        model = load_jdec(repo, device)
    else:
        from model_qamr_v12 import QAMRNetBitstreamV11
        from benchmark_qamr_recheck import tiled_forward
        from dataset_bitstream_libjpeg import read_jpeg_bitstream
        model = QAMRNetBitstreamV11(128)
        checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    torch.set_grad_enabled(False)
    manifest = json.loads((args.out / "manifest.json").read_text())
    print(f"{method}: weights loaded, parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    for item in manifest["images"]:
        path = args.out / "input_jpeg" / (item["name"] + ".jpg")
        if digest(path) != item["jpeg_sha256"]:
            raise ValueError(f"Input JPEG has changed: {path}")
        # Use OpenCV decoding for all RGB-input methods, matching the benchmark.
        import cv2
        rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(device) / 255
        if method == "FBCNN":
            prediction, _ = model(x)
        elif method == "EARN":
            with Image.open(path) as jpeg:
                qt = torch.tensor(jpeg.quantization[0], dtype=torch.float32, device=device).unsqueeze(0) / 255
            prediction = model(x * 2 - 1, qt, test_mode=True, stage_num=3)
            if isinstance(prediction, (tuple, list)):
                prediction = prediction[-1]
            prediction = prediction * 0.5 + 0.5
        elif method == "JDEC":
            dimensions, qt, y, c = dm.read_coefficients(str(path))
            def array(value):
                if torch.is_tensor(value):
                    value = value.detach().cpu().numpy()
                return np.asarray(value, dtype=np.float32)
            qt, y, c = map(array, (qt, y, c))
            if qt.shape != (3, 8, 8) or not np.array_equal(qt[1], qt[2]):
                raise ValueError("JDEC adapter requires three tables with matching Cb/Cr quantization")
            if tuple(map(int, dimensions[0])) != rgb.shape[:2]:
                raise ValueError("JDEC coefficient-reader dimensions disagree with shared JPEG")
            y, c = pad_jdec(y, c)
            # Cast to float BEFORE dequantization, then use official JDEC normalization.
            y = np.clip(y * qt[0], -1024, 1016)
            c = np.clip(c * qt[1], -1024, 1016)
            inputs = (y, c, np.stack((qt[0], qt[1])))
            tensors = [torch.from_numpy(np.ascontiguousarray(2 * (v + 1024) / 2040 - 1)).unsqueeze(0).to(device) for v in inputs]
            prediction = model(*tensors) + 0.5
        else:
            ql, qc, yq, cq = read_jpeg_bitstream(str(path))
            yq = torch.from_numpy(yq).float()
            stats = torch.zeros(10, dtype=torch.float32)
            stats[0] = manifest["qf"] / 100
            stats[1] = yq[:1].abs().mean() / 1000
            stats[2] = yq[1:].abs().mean() / 50
            inputs = (yq, torch.from_numpy(cq).float(), torch.from_numpy(ql).float(), torch.from_numpy(qc).float(), stats)
            tensors = [value.unsqueeze(0).to(device) for value in inputs]
            prediction = tiled_forward(model, x, *tensors, tile_size=192, overlap=32)
        if prediction.ndim != 4 or prediction.shape[0:2] != (1, 3):
            raise ValueError(f"Unexpected {method} prediction shape: {prediction.shape}")
        height, width = item["height"], item["width"]
        if prediction.shape[-2] < height or prediction.shape[-1] < width:
            raise ValueError(f"{method} output is smaller than the original image")
        prediction = prediction[0, :, :height, :width].detach().cpu().permute(1, 2, 0).numpy()
        if not np.isfinite(prediction).all():
            raise ValueError(f"Nonfinite {method} prediction: {item['name']}")
        pixels = np.rint(np.clip(prediction, 0, 1) * 255).astype(np.uint8)
        save_rgb(args.out / method / (item["name"] + ".png"), pixels)
        print(f"{method}: {item['name']} saved {width}x{height}", flush=True)
        del prediction
        torch.cuda.empty_cache()


def measure(args):
    sys.path.insert(0, str(args.pro))
    from benchmark_qamr_recheck import psnr, ssim, ycbcr

    manifest = json.loads((args.out / "manifest.json").read_text())
    rows = []
    for item in manifest["images"]:
        reference = read_rgb(args.out / "Reference" / (item["name"] + ".png"))
        for method in LABELS[1:]:
            path = args.out / method / (item["name"] + ".png")
            prediction = read_rgb(path)
            if prediction.shape != reference.shape:
                raise ValueError(f"Shape mismatch for {path}")
            rows.append({"image": item["name"], "method": method,
                         "width": item["width"], "height": item["height"],
                         "psnr_rgb": psnr(prediction, reference),
                         "psnr_y": psnr(ycbcr(prediction)[0], ycbcr(reference)[0]),
                         "ssim_rgb": ssim(prediction, reference)})
    with (args.out / "per_image_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"images": len(manifest["images"]), "sample_scope": manifest["sample_scope"], "methods": {}}
    for method in LABELS[1:]:
        subset = [row for row in rows if row["method"] == method]
        summary["methods"][method] = {metric: float(np.mean([row[metric] for row in subset]))
                                        for metric in ("psnr_rgb", "psnr_y", "ssim_rgb")}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def make_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    manifest = json.loads((args.out / "manifest.json").read_text())
    with (args.out / "per_image_scores.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scores = {(row["image"], row["method"]): float(row["psnr_rgb"]) for row in rows}
    crop_path = args.out / "crops.json"
    if crop_path.is_file():
        crops = json.loads(crop_path.read_text())
    else:
        crops = {item["name"]: [0.30, 0.25, 0.65, 0.65] for item in manifest["images"]}
        write_json(crop_path, crops)
    figure_items = manifest["images"][:3]
    for item in figure_items:
        name = item["name"]
        height, width = item["height"], item["width"]
        fx0, fy0, fx1, fy1 = crops[name]
        if not (0 <= fx0 < fx1 <= 1 and 0 <= fy0 < fy1 <= 1):
            raise ValueError(f"Invalid crop fractions for {name}: {crops[name]}")
        x0, x1 = round(fx0 * width), round(fx1 * width)
        y0, y1 = round(fy0 * height), round(fy1 * height)
        fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.6), layout="constrained")
        for c, method in enumerate(LABELS):
            image = read_rgb(args.out / method / (name + ".png"))
            axes[0, c].imshow(image)
            axes[0, c].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor="red", linewidth=0.8))
            axes[0, c].set_title(f"JPEG QF{manifest['qf']}" if method == "JPEG" else method, fontsize=8)
            axes[1, c].imshow(image[y0:y1, x0:x1], interpolation="nearest")
            for ax in axes[:, c]:
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            label = name if method == "Reference" else f"{scores[name, method]:.2f} dB"
            axes[1, c].set_xlabel(label, fontsize=7)
        fig.supxlabel("Labels report full-image RGB PSNR. Bottom panels show the same crop.", fontsize=7)
        fig.savefig(args.out / f"comparison_{name}.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(args.out / f"comparison_{name}.png", bbox_inches="tight", dpi=200)
        plt.close(fig)
    print(f"Saved per-image PDF/PNG figures in {args.out}", flush=True)


def main():
    root = Path.home() / "jpeg_artifact"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pro", type=Path, default=root / "pro")
    parser.add_argument("--baselines", type=Path, default=root / "baselines")
    parser.add_argument("--data", type=Path, default=root / "data/val_datasets/LIVE1")
    parser.add_argument("--ckpt", type=Path, default=root / "project/checkpoints/v12_etaexp_qc01_20261015_best.pth")
    parser.add_argument("--qf", type=int, default=10)
    parser.add_argument("--images", default="buildings,caps,carnivaldolls")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--render-only", action="store_true", help="Rebuild figures after editing crops.json")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("pro", "baselines", "data", "ckpt"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not 1 <= args.qf <= 100:
        parser.error("--qf must be between 1 and 100")
    if args.out is None:
        args.out = args.pro / ("visual_single_qf" + str(args.qf) + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    args.out = args.out.expanduser().resolve()
    if args.worker:
        run_worker(args)
        return
    if args.render_only:
        make_figures(args)
        return
    prepare(args)
    script = Path(__file__).resolve()
    for method in METHODS:
        command = [sys.executable, "-u", str(script), "--worker", method,
                   "--pro", str(args.pro), "--baselines", str(args.baselines),
                   "--ckpt", str(args.ckpt), "--out", str(args.out)]
        print(f"\nRunning {method} on the shared JPEGs", flush=True)
        with (args.out / "logs" / (method + ".log")).open("w") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                status = child.wait()
        if status != 0:
            raise RuntimeError(f"{method} failed. See {args.out / 'logs' / (method + '.log')}")
    measure(args)
    make_figures(args)
    print(f"COMPLETE: {args.out}", flush=True)


if __name__ == "__main__":
    main()
