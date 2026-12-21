from pathlib import Path
import csv
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path.home() / "QAMR_FINAL_V2"

SHARED = (
    Path.home() / "QAMR_VISUAL_RECOVERY"
    / "work/shared/LIVE1/QF10"
)

NATIVE = Path.home() / "QAMR_NATIVE_VISUAL_RECOVERY"

NATIVE_CSV = (
    ROOT / "work/native_diagnostic/LIVE1/QF10"
    / "JDEC_native_AMP_scores.csv"
)

OUT = ROOT / "paper_results/visuals/native_comparison"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0, str(ROOT / "research/pro/qamr_validation_suite")
)

from validation_core import read_rgb, pixel_digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(path):
    with path.open(newline="") as f:
        return {
            row["image"]: row
            for row in csv.DictReader(f)
        }


def verify_output(path, row):
    assert path.is_file(), f"Missing: {path}"

    img = read_rgb(path)

    assert pixel_digest(img) == row["output_pixel_sha256"], (
        f"Output pixel hash mismatch: {path}"
    )

    assert img.shape == (
        int(row["height"]),
        int(row["width"]),
        3
    ), f"Incorrect image dimensions: {path}"

    print("VERIFIED:", path.name, row["method"])
    return img


METHODS = ["JPEG", "FBCNN", "EARN", "QAMR"]

scores = {
    method: load_scores(
        SHARED / f"{method}_scores.csv"
    )
    for method in METHODS
}

native_scores = load_scores(NATIVE_CSV)

manifest = json.loads(
    (SHARED / "manifest.json").read_text()
)

images = {
    im["name"]: im
    for im in manifest["images"]
}

CASES = [
    (5, "0003_buildings", "buildings"),
    (6, "0004_caps", "caps"),
    (7, "0005_carnivaldolls", "carnivaldolls")
]

all_records = []


def metric_label(row):
    return (
        f"PSNR-RGB: {float(row['psnr_rgb']):.4f} dB\n"
        f"PSNR-Y: {float(row['psnr_y']):.4f} dB\n"
        f"SSIM: {float(row['ssim_rgb']):.4f}\n"
        f"MS-SSIM: {float(row['ms_ssim']):.4f}\n"
        f"LPIPS: {float(row['lpips']):.4f}\n"
        f"DISTS: {float(row['dists']):.4f}\n"
        f"MUSIQ: {float(row['musiq']):.2f}"
    )


for number, name, short in CASES:

    im = images[name]
    ref_path = ROOT / im["source"]
    ref = read_rgb(ref_path)

    assert sha(ref_path) == im["source_sha256"]
    assert pixel_digest(ref) == im["reference_pixel_sha256"]

    h, w = ref.shape[:2]

    shared_jpeg = SHARED / "input_jpeg" / f"{name}.jpg"

    native_jpeg = (
        NATIVE / "JDEC_native_AMP" / f"{name}.jpg"
    )

    native_png = (
        NATIVE / "JDEC_native_AMP" / f"{name}.png"
    )

    nr = native_scores[name]

    assert nr["reference_sha256"] == pixel_digest(ref)
    assert sha(native_jpeg) == nr["input_sha256"], (
        "Native JPEG input hash mismatch"
    )

    native_output = verify_output(native_png, nr)

    shared_outputs = {}

    for method in METHODS:

        row = scores[method][name]

        assert row["reference_sha256"] == pixel_digest(ref)
        assert sha(shared_jpeg) == row["input_sha256"]

        shared_outputs[method] = verify_output(
            SHARED / method / f"{name}.png",
            row
        )

        all_records.append(row)

    all_records.append(nr)

    native_input = read_rgb(native_jpeg)[:h, :w]

    panels = [
        ("Ground truth", ref, None),
        ("JPEG", shared_outputs["JPEG"], scores["JPEG"][name]),
        ("FBCNN", shared_outputs["FBCNN"], scores["FBCNN"][name]),
        ("EARN", shared_outputs["EARN"], scores["EARN"][name]),
        ("Native JPEG", native_input, None),
        ("JDEC (native)", native_output, nr),
        ("QAMR", shared_outputs["QAMR"], scores["QAMR"][name])
    ]

    # Same central crop coordinates for every panel.
    x1, x2 = int(w * 0.30), int(w * 0.65)
    y1, y2 = int(h * 0.25), int(h * 0.65)

    fig, axes = plt.subplots(
        3, 7,
        figsize=(19, 8.2),
        gridspec_kw={
            "height_ratios": [1.15, 1.25, 1.0]
        }
    )

    for j, (title, img, row) in enumerate(panels):

        color = (
            "#007A46" if title == "QAMR"
            else "#173C70" if title in (
                "Native JPEG", "JDEC (native)"
            )
            else "#222222"
        )

        ax = axes[0, j]
        ax.imshow(img)
        ax.set_title(
            title, fontsize=13,
            fontweight="bold", color=color
        )

        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="red",
                linewidth=1.8
            )
        )

        ax.axis("off")

        ax = axes[1, j]

        ax.imshow(
            img[y1:y2, x1:x2],
            interpolation="nearest"
        )

        ax.axis("off")

        ax = axes[2, j]
        ax.axis("off")

        if row is not None:
            label = metric_label(row)

        elif title == "Ground truth":
            label = f"Reference image\n{w} x {h} pixels"

        else:
            label = (
                "Native JDEC input\n"
                "1120 x 1120 coded canvas\n"
                "Original extent displayed\n"
                "Input metrics not evaluated"
            )

        ax.text(
            0.03, 0.98,
            label,
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            linespacing=1.5
        )

    fig.suptitle(
        f"LIVE1 — {short.capitalize()} | QF 10",
        fontweight="bold",
        fontsize=19,
        y=0.98
    )

    fig.text(
        0.5, 0.035,
        "JPEG, FBCNN, EARN and QAMR use the same JPEG bitstream. "
        "Native JDEC uses its own reflected-canvas preprocessing. "
        "Metrics are calculated over the full original image.",
        ha="center",
        fontsize=10
    )

    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.88,
        bottom=0.10,
        wspace=0.12,
        hspace=0.14
    )

    stem = OUT / f"Figure_{number}_{short}_QF10"

    for ext in ("png", "pdf", "svg"):
        path = stem.with_suffix("." + ext)
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )
        print("SAVED:", path)

    plt.close(fig)

    print("Crop coordinates:", x1, y1, x2, y2)


with (OUT / "verified_visual_metrics.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(all_records[0])
    )
    writer.writeheader()
    writer.writerows(all_records)

print("\n===== FIGURES 5–7 COMPLETE =====")
print("Verified scored outputs:", len(all_records))
print("Output directory:", OUT)
