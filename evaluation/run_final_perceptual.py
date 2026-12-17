#!/usr/bin/env python3
"""Export the specified QAMR checkpoint, verify its images, and score HQGN cases.

This script uses the project's existing exporter. It never trains a model.
Third-party metric imports occur only after argument parsing and image checks.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone

DATASETS = {"LIVE1": 29, "Urban100": 100}
METRICS = ("lpips", "dists", "musiq")
# HQGN, Table 2, journal PDF p. 7. Only its published HQGN row is used.
HQGN = {
    ("LIVE1", 5): (0.3737, 0.2293, 63.64),
    ("LIVE1", 10): (0.2446, 0.1757, 71.26),
    ("LIVE1", 20): (0.1544, 0.1296, 74.02),
    ("Urban100", 5): (0.2241, 0.2022, 69.44),
    ("Urban100", 10): (0.1384, 0.1568, 72.69),
    ("Urban100", 20): (0.0848, 0.1190, 73.35),
}
IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def source_images(data_root):
    result = {}
    for dataset, expected in DATASETS.items():
        folder = data_root / dataset
        if not folder.is_dir():
            raise ValueError(f"Dataset folder missing: {folder}")
        images = {}
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                if path.stem in images:
                    raise ValueError(f"Duplicate source image stem: {dataset}/{path.stem}")
                images[path.stem] = path
        if len(images) != expected:
            raise ValueError(f"{folder}: expected {expected} source images, found {len(images)}")
        result[dataset] = images
    return result


def export_index(folder):
    """Recognize dataset/QF folders, including LIVE1/QF10 or LIVE1_QF10."""
    if not folder.is_dir():
        raise ValueError(f"Export directory missing: {folder}")
    found = {}
    for path in sorted(folder.rglob("*.png")):
        parent = path.relative_to(folder).parent.as_posix()
        matches = [d for d in DATASETS if d.lower() in parent.lower()]
        qf_match = re.search(r"qf[_ =-]*(\d+)", parent, re.IGNORECASE)
        if not qf_match:
            numeric = [p for p in path.relative_to(folder).parts[:-1] if p in {"5", "10", "20"}]
            qf = int(numeric[-1]) if numeric else None
        else:
            qf = int(qf_match.group(1))
        if len(matches) != 1 or qf not in {5, 10, 20}:
            raise ValueError(f"Unrecognized dataset/QF export path: {path}")
        key = (matches[0], qf, path.stem)
        if key in found:
            raise ValueError(f"Duplicate exported case: {key}")
        found[key] = path
    return found


def verify_exports(root, sources, locked_inventory=None):
    from PIL import Image
    import numpy as np

    restored = export_index(root / "restored")
    references = export_index(root / "references")
    expected = {(d, q, name) for d in DATASETS for q in (5, 10, 20) for name in sources[d]}
    for kind, actual in (("restored", restored), ("references", references)):
        if set(actual) != expected:
            missing = sorted(expected - set(actual))[:8]
            extra = sorted(set(actual) - expected)[:8]
            raise ValueError(f"{kind}: expected 387 cases; found {len(actual)}. Missing: {missing}; extra: {extra}")
    inventory = {}
    for key in sorted(expected):
        dataset, qf, name = key
        try:
            with Image.open(restored[key]) as im:
                im.load()
                size = im.size
            with Image.open(references[key]) as im:
                im.load()
                reference = np.array(im.convert("RGB"))
                reference_size = im.size
            with Image.open(sources[dataset][name]) as im:
                original = np.array(im.convert("RGB"))
        except Exception as exc:
            raise ValueError(f"Unreadable image in {key}: {exc}") from exc
        if size != reference_size or reference.shape != original.shape:
            raise ValueError(f"Image dimensions do not match the original scored extent: {key}")
        if not np.array_equal(reference, original):
            raise ValueError(f"Exported reference pixels differ from the dataset source: {key}")
        for path in (restored[key], references[key]):
            relative = path.relative_to(root).as_posix()
            digest = sha256(path)
            if locked_inventory is not None and locked_inventory.get(relative) != digest:
                raise ValueError(f"Export file changed since the recorded checkpoint export: {path}")
            inventory[relative] = digest
    for dataset, n in DATASETS.items():
        for qf in (5, 10, 20):
            print(f"Verified {dataset} QF{qf}: {n} matching readable RGB pairs", flush=True)
    return restored, references, inventory


def write_comparison(root, summary, local_name="QAMR (L)", draft=False):
    by_case = {(r["dataset"], int(r["qf"])): r for r in summary}
    rows = []
    for dataset in DATASETS:
        for qf in (5, 10, 20):
            row = {"dataset": dataset, "qf": qf}
            for metric, published in zip(METRICS, HQGN[(dataset, qf)]):
                measured = float(by_case[(dataset, qf)][metric + "_mean"])
                row["HQGN_" + metric] = published
                row["QAMR_" + metric] = measured
                row["QAMR_minus_HQGN_" + metric] = measured - published
            rows.append(row)
    with (root / "comparison_with_HQGN.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    caption = (
        "Independent perceptual comparison on single-compressed color JPEGs. "
        "Each QF group lists LPIPS $\\downarrow$ / DISTS $\\downarrow$ / MUSIQ $\\uparrow$. "
        "P denotes the published HQGN scores from Table~2~\\cite{hqgn}; L denotes local QAMR measurements. "
        "The rows come from separate evaluations and do not establish a common-input paired ranking. "
        "QF5 is an additional test setting beyond the main QF10--40 benchmark."
    )
    if draft:
        caption += " Final-checkpoint linkage of these current exports remains unconfirmed."
    lines = [
        "% Requires booktabs. Insert in Results and Analysis.",
        "\\begin{table*}[!t]", "\\centering", "\\footnotesize",
        "\\caption{" + caption + "}", "\\label{tab:perceptual_hqgn}",
        "\\setlength{\\tabcolsep}{8pt}", "\\renewcommand{\\arraystretch}{1.1}",
        "\\begin{tabular}{llccc}", "\\toprule",
        r"Dataset & Method & QF5 & QF10 & QF20 \\", "\\midrule",
    ]
    for dataset, n in DATASETS.items():
        pub = [" / ".join((f"{v[0]:.4f}", f"{v[1]:.4f}", f"{v[2]:.2f}")) for v in [HQGN[(dataset, q)] for q in (5, 10, 20)]]
        local = []
        for qf in (5, 10, 20):
            s = by_case[(dataset, qf)]
            local.append(f"{float(s['lpips_mean']):.4f} / {float(s['dists_mean']):.4f} / {float(s['musiq_mean']):.2f}")
        lines.append(f"{dataset} ($N={n}$) & HQGN (P) & " + " & ".join(pub) + r" \\")
        lines.append(" & " + local_name + " & " + " & ".join(local) + r" \\")
        if dataset == "LIVE1":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (root / "perceptual_comparison.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    comparisons = {m: {"better": 0, "tie": 0, "worse": 0} for m in METRICS}
    for row in rows:
        for metric in METRICS:
            decimals = 2 if metric == "musiq" else 4
            local = round(row["QAMR_" + metric], decimals)
            published = round(row["HQGN_" + metric], decimals)
            if local == published:
                comparisons[metric]["tie"] += 1
            elif (local > published) == (metric == "musiq"):
                comparisons[metric]["better"] += 1
            else:
                comparisons[metric]["worse"] += 1
    write_json(root / "comparison_counts_at_published_precision.json", comparisons)
    if not draft:
        text = (
            "\\subsection{Perceptual evaluation}\n"
            "LPIPS~\\cite{lpips} and DISTS~\\cite{dists} assess reference-based "
            "perceptual similarity; lower scores are preferred. "
            "MUSIQ~\\cite{musiq} predicts quality from the restored image alone, "
            "with higher scores preferred. The evaluation covers all 29 LIVE1 "
            "and 100 Urban100 images at QFs 5, 10, and 20, giving 387 image--QF "
            "cases. QF5 is an additional setting beyond the main QF10--40 benchmark.\n\n"
            "\\input{perceptual_comparison.tex}\n\n"
            "Table~\\ref{tab:perceptual_hqgn} compares the local scores with the "
            "published HQGN results. At the published precision, local LPIPS "
            f"is lower in {comparisons['lpips']['better']} of the six dataset--QF "
            f"settings, and DISTS is lower in {comparisons['dists']['better']}. "
            f"MUSIQ is higher in {comparisons['musiq']['better']} settings and "
            f"ties in {comparisons['musiq']['tie']}. These are descriptive "
            "comparisons between independent evaluations, rather than a "
            "common-input paired experiment.\n"
        )
        (root / "perceptual_results_section.tex").write_text(text, encoding="utf-8")


def score(root, restored, references, device):
    import torch
    import pyiqa
    import numpy as np
    from PIL import Image

    actual_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    print(f"Metric device: {actual_device}", flush=True)
    models = {name: pyiqa.create_metric(name, device=actual_device).eval() for name in METRICS}
    def tensor(path):
        with Image.open(path) as im:
            a = np.array(im.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(a.transpose(2, 0, 1).copy()).unsqueeze(0).to(actual_device)
    fields = ["dataset", "qf", "image", "width", "height", *METRICS]
    rows = []
    with (root / "per_image_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        with torch.inference_mode():
            for i, key in enumerate(sorted(restored), 1):
                pred = tensor(restored[key])
                ref = tensor(references[key])
                values = {name: float((model(pred) if name == "musiq" else model(pred, ref)).item()) for name, model in models.items()}
                if not all(math.isfinite(v) for v in values.values()):
                    raise ValueError(f"Non-finite metric for {key}: {values}")
                row = {"dataset": key[0], "qf": key[1], "image": key[2], "width": int(pred.shape[-1]), "height": int(pred.shape[-2]), **values}
                writer.writerow(row)
                f.flush()
                rows.append(row)
                print(f"[{i}/387] {key[0]} QF{key[1]} {key[2]}: " + " ".join(f"{m}={values[m]:.6f}" for m in METRICS), flush=True)
                del pred, ref
    summary = []
    for dataset, n in DATASETS.items():
        for qf in (5, 10, 20):
            group = [r for r in rows if r["dataset"] == dataset and r["qf"] == qf]
            if len(group) != n:
                raise ValueError(f"Incomplete scored group: {dataset} QF{qf}")
            s = {"dataset": dataset, "qf": qf, "n_images": n}
            for metric in METRICS:
                values = [r[metric] for r in group]
                s[metric + "_mean"] = statistics.mean(values)
                s[metric + "_std"] = statistics.stdev(values)
            summary.append(s)
    with (root / "summary_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_comparison(root, summary)
    return summary, {"torch": torch.__version__, "pyiqa": importlib.metadata.version("pyiqa"), "device": actual_device}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True, help="A NEW directory for a fresh checkpoint-linked export.")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--metrics-only", action="store_true", help="Score verified exports previously produced by THIS script; checks their recorded hashes.")
    ap.add_argument("--validate-only", action="store_true", help="Export and verify images, without loading perceptual metric models.")
    args = ap.parse_args()
    project = args.project_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    data = args.data_root.expanduser().resolve()
    root = args.out_root.expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint missing: {checkpoint}")
    sources = source_images(data)
    digest = sha256(checkpoint)
    manifest_path = root / "run_manifest.json"
    if args.metrics_only:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("checkpoint_sha256") != digest or not manifest.get("export_verified"):
            raise ValueError("This folder does not contain a verified export of the supplied checkpoint made by this script.")
        if manifest.get("data_root") != str(data):
            raise ValueError("Data root differs from the recorded export.")
        restored, references, inventory = verify_exports(root, sources, manifest["exported_files_sha256"])
    else:
        exporter = project / "export_qamr_perceptual_images.py"
        if not exporter.is_file():
            raise ValueError(f"Existing project exporter missing: {exporter}")
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Output folder is not empty: {root}. Choose a new folder, or use --metrics-only for a previously verified run.")
        root.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(exporter), "--ckpt", str(checkpoint), "--data_root", str(data), "--benches", "LIVE1,Urban100", "--qfs", "5,10,20", "--tile_size", "192", "--overlap", "32", "--out_root", str(root)]
        source_hashes = {name: sha256(project / name) for name in ("export_qamr_perceptual_images.py", "model_qamr_v12.py", "cubic_bspline_kan.py", "dataset_bitstream_libjpeg.py") if (project / name).is_file()}
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "data_root": str(data), "out_root": str(root), "export_command": command, "source_files_sha256": source_hashes, "tile_size": 192, "overlap": 32, "export_verified": False, "metrics_completed": False, "std_convention": "sample standard deviation, ddof=1", "published_source": "HQGN Table 2, journal PDF page 7; independently published evaluation"}
        write_json(manifest_path, manifest)
        print("Exporting the specified checkpoint to:", root, flush=True)
        with (root / "export.log").open("w") as log:
            proc = subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = proc.wait()
        if returncode:
            raise RuntimeError(f"Export exited with code {returncode}. Read {root / 'export.log'}. No complete perceptual table was produced.")
        if sha256(checkpoint) != digest:
            raise ValueError("Checkpoint file changed during export.")
        for name, expected in source_hashes.items():
            if sha256(project / name) != expected:
                raise ValueError(f"Project source changed during export: {name}")
        restored, references, inventory = verify_exports(root, sources)
        manifest.update(export_verified=True, exported_files_sha256=inventory)
        write_json(manifest_path, manifest)
    if args.validate_only:
        print("All 387 pairs verified. Metric calculation was not requested.")
        return
    summary, versions = score(root, restored, references, args.device)
    manifest.update(metrics_completed=True, software=versions, metric_models={m: m for m in METRICS}, input_range="RGB [0,1]", score_directions={"lpips": "lower", "dists": "lower", "musiq": "higher"}, summary=summary)
    write_json(manifest_path, manifest)
    print("Completed 387 cases. Final files:")
    for name in ("summary_metrics.csv", "per_image_metrics.csv", "comparison_with_HQGN.csv", "perceptual_comparison.tex", "perceptual_results_section.tex", "run_manifest.json"):
        print(root / name)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
