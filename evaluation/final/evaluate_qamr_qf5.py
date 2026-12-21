import csv
import json
import hashlib
import shutil
import subprocess
import sys
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "QAMR_FINAL_V2"
OUT = Path.home() / "QAMR_QF5_EVALUATION"

EXPECTED = (
    "9e502437a6942a153456833baaf54188"
    "d37f629f7f75b1894fd750a467183726"
)

METRICS = [
    "psnr_rgb", "psnr_y", "ssim_rgb",
    "psnr_b_local", "ms_ssim",
    "lpips", "dists", "musiq"
]

COUNTS = {"LIVE1": 29, "Urban100": 100}

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

OUT.mkdir(exist_ok=True)

for name in ("research",):
    p = OUT / name

    if not p.exists():
        p.symlink_to(
            ROOT / name,
            target_is_directory=True
        )

ckpt = (
    OUT / "research/project/checkpoints/"
    "v12_etaexp_qc01_20261015_best.pth"
)

assert sha(ckpt) == EXPECTED
print("CHECKPOINT SHA256 VERIFIED", flush=True)

(OUT / "provenance").mkdir(exist_ok=True)

shutil.copy2(
    ROOT / "provenance/metric_protocol.json",
    OUT / "provenance/metric_protocol.json"
)

script = OUT / "qamr_final_evaluation.py"

shutil.copy2(
    ROOT / "qamr_final_evaluation.py",
    script
)

inventory = json.loads(
    (ROOT / "provenance/inputs.json").read_text()
)

groups = {}

def encode(im, qf):
    ref = ROOT / im["source"]

    assert sha(ref) == im["source_sha256"]

    bgr = cv2.imread(
        str(ref), cv2.IMREAD_COLOR
    )

    assert bgr is not None

    h, w = bgr.shape[:2]

    assert (h, w) == (
        im["height"], im["width"]
    )

    padded = cv2.copyMakeBorder(
        bgr,
        0, (-h) % 16,
        0, (-w) % 16,
        cv2.BORDER_REPLICATE
    )

    ok, encoded = cv2.imencode(
        ".jpg",
        padded,
        [cv2.IMWRITE_JPEG_QUALITY, qf]
    )

    assert ok
    return encoded.tobytes()

# Verify the encoder before any new inference.
for dataset, expected_count in COUNTS.items():

    ims = [
        im for im in inventory
        if im["dataset"] == dataset
        and int(im["qf"]) == 10
    ]

    assert len(ims) == expected_count
    assert len({im["name"] for im in ims}) == expected_count

    for im in ims:

        encoded = encode(im, 10)

        actual = hashlib.sha256(
            encoded
        ).hexdigest()

        assert actual == im["jpeg_sha256"], (
            "QF10 encoder reproduction failed",
            dataset, im["name"]
        )

    groups[dataset] = ims

    print(
        dataset,
        "QF10 ENCODER VERIFIED:",
        len(ims), "images",
        flush=True
    )

all_rows = []
summary = []

for dataset, ims in groups.items():

    folder = OUT / "work/shared" / dataset / "QF5"
    jpegdir = folder / "input_jpeg"
    jpegdir.mkdir(parents=True, exist_ok=True)

    new_images = []

    for original in ims:

        im = dict(original)

        name = im["name"]

        src = ROOT / im["source"]
        ref = OUT / im["source"]

        ref.parent.mkdir(
            parents=True, exist_ok=True
        )

        if not ref.exists():
            shutil.copy2(src, ref)

        assert sha(ref) == im["source_sha256"]

        jp = jpegdir / (name + ".jpg")
        jp.write_bytes(encode(im, 5))

        im["qf"] = 5
        im["jpeg_path"] = str(
            jp.relative_to(OUT)
        )
        im["jpeg_sha256"] = sha(jp)

        new_images.append(im)

    save_json(
        folder / "manifest.json",
        {
            "dataset": dataset,
            "qf": 5,
            "images": new_images,
            "sample_scope": "full benchmark split"
        }
    )

    for method in ("JPEG", "QAMR"):

        print(
            "\nEVALUATING", dataset, "QF5", method,
            flush=True
        )

        common = [
            sys.executable, "-u", str(script),
            "--out", str(OUT),
            "--folder", str(folder),
            "--method", method,
            "--kind", "shared"
        ]

        scores = folder / f"{method}_scores.csv"
        marker = folder / f"{method}_complete.json"

        if marker.exists() and scores.exists():

            info = json.loads(marker.read_text())

            assert sha(scores) == info["scores_sha256"]

            existing = read_csv(scores)

            assert len(existing) == COUNTS[dataset]
            assert len({r["image"] for r in existing}) == COUNTS[dataset]

            expected_inputs = {
                im["name"]: im for im in new_images
            }

            for row in existing:
                im = expected_inputs[row["image"]]
                assert row["input_sha256"] == im["jpeg_sha256"]
                assert row["reference_sha256"] == im["reference_pixel_sha256"]
                assert sha(
                    folder / method / (row["image"] + ".png")
                ) == row["output_sha256"]

            print("COMPLETED GROUP VERIFIED")

        else:

            if method != "JPEG":
                subprocess.run(
                    common + ["--internal", "worker"],
                    check=True
                )

            subprocess.run(
                common + ["--internal", "score"],
                check=True
            )

        info = json.loads(marker.read_text())
        assert sha(scores) == info["scores_sha256"]

        rows = read_csv(scores)

        assert len(rows) == COUNTS[dataset]

        result = {
            "dataset": dataset,
            "qf": 5,
            "method": method,
            "images": len(rows)
        }

        for metric in METRICS:

            values = [
                float(r[metric]) for r in rows
            ]

            assert all(
                math.isfinite(v) for v in values
            )

            result[metric] = float(np.mean(values))

        summary.append(result)
        all_rows.extend(rows)

        print(
            json.dumps(result, indent=2),
            flush=True
        )

write_csv(
    OUT / "QF5_per_image.csv",
    all_rows
)

write_csv(
    OUT / "QF5_summary.csv",
    summary
)

assert len(all_rows) == 258
assert len(summary) == 4

print("\n===== QF5 EVALUATION COMPLETE =====")
print("QAMR images: 129")
print("JPEG images: 129")
print("Total scored outputs: 258")
print("Metric entries: 2064")
print("Results:", OUT / "QF5_summary.csv")

