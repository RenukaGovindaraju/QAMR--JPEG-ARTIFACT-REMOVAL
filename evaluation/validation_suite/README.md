# QAMR validation experiments

This package prepares the requested validation work. It does not submit the paper, edit the current manuscript, replace the original model weights, or invent experimental results.

The author's HP workstation, datasets, and checkpoints were not accessible in the document-production environment. The CPU/data-flow tests in `local_test_log.txt` use synthetic temporary images. Real overlap screening, JPEG calibration, GPU baseline inference, and retraining must run on the workstation. The GPU paths are not claimed to have been executed here.

## Start with the first two experiments

Download `QAMR_Validation_Suite.zip` to Downloads, then run:

```bash
conda activate jpeg_restoration
cd "$HOME/jpeg_artifact/pro"
unzip -n "$HOME/Downloads/QAMR_Validation_Suite.zip"
cd qamr_validation_suite
bash run_first_checks.sh
```

The first script runs the overlap audit and decoded-JPEG calibration. It does not load model weights. It writes new outputs under a timestamped `~/jpeg_artifact/pro/qamr_validation_*` folder, and records that path in `latest_run.txt`.

Known default paths are:

| Resource | Path below `~/jpeg_artifact/` |
|---|---|
| Training archive | `pro/data/train_extended` |
| LIVE1 | `data/val_datasets/LIVE1` |
| BSDS500 color test | `data/val_datasets/BSDS500_testsets/testsets/BSDS500_color` |
| Urban100 | `data/val_datasets/Urban100` |
| Kodak validation | `data/val_datasets/Kodak24` |
| QAMR checkpoint | `project/checkpoints/v12_etaexp_qc01_20261015_best.pth` |

If the actual training archive is elsewhere, set `QAMR_TRAIN_ROOT` to its real path before starting. The script reports a missing directory; it does not guess its contents. `QAMR_PROJECT_DIR` and `QAMR_DATA_ROOT` optionally override the other roots.

The existing environment should already contain NumPy, Pillow, SciPy, and OpenCV. Preflight reports missing dependencies. No package is installed by these runners. PyTorch, CUDA, jpegio, and the installed baseline repositories are needed for the model experiments.

## What experiment 1 produces

The audit examines all 329 test images and the 24 Kodak validation images. It inventories the source loader's six filename patterns, distinguishes broken symlinks from valid files, detects directory cycles, records file and decoded-pixel SHA-256 hashes, counts unique decoded training images, and screens 64-bit perceptual hashes. Test hashes cover the eight right-angle rotations and reflections.

Read:

- `overlap/report.json` for coverage, counts, and outcome.
- `overlap/exact_matches.csv` for exact file/pixel matches.
- `overlap/perceptual_candidates.csv` for near-duplicate candidates requiring inspection.
- `overlap/decode_errors.csv` and `excluded_paths.csv` for coverage problems.
- `overlap/fingerprints.json` for the complete auditable inventory.

A pHash threshold of 8/64 is a screening setting, not a proof criterion. Different images can have similar hashes, and cropped/rescaled derivatives can escape the screen. Inspect candidates and establish the original training sources and checkpoint lineage. An inventory of the current archive does not prove what a historical checkpoint saw.

To collect the actual trusted checkpoint metadata and current training-source hashes without running a model:

```bash
run_dir="$(cat latest_run.txt)"
python collect_provenance.py --overlap-report "$run_dir/overlap/report.json" \
  --out "$run_dir/training_provenance.json"
```

This collector labels script defaults separately from checkpoint metadata. It does not claim that current source files are the versions used during the original training run.

Exit 2 means incomplete coverage. Exit 3 means exact overlap was found. Either outcome is preserved in the report. Calibration still runs when the overlap audit completes with these statuses. The first runner returns the overlap status at the end, so do not mistake that nonzero exit for a calibration failure.

Do not remove test images and continue reporting the original 29/200/100 split sizes. If a model actually trained on benchmark images, either retrain using a documented clean training set or identify and report a different filtered benchmark explicitly.

## What experiment 2 produces

Calibration saves each JPEG once and verifies 4:2:0 sampling. It uses the same OpenCV decoding, right/bottom edge padding to 16 before encoding, full original scoring extent, RGB/Y PSNR, valid-window RGB SSIM, and exact local PSNR-B function as the existing recheck pipeline. No model checkpoint is required.

Read:

- `calibration/jpeg_summary.csv`: the 12 new decoded-JPEG rows.
- `calibration/jpeg_per_image.csv`: all 1,316 per-image scores.
- `calibration/jpeg_vs_published.csv`: differences from the JPEG rows transcribed from HQGN Table 1.
- `calibration/manifest.json`: JPEG and reference identities, dimensions, QFs, quantization tables, metric hashes, and software environment.
- `calibration/opencv_build_information.txt`: the actual JPEG codec build details.

The local blocking metric is labeled `psnr_b_local`. Its preserved source hash is `091f7467dcc2ab681ed33487bd18b03b0fbd11aa166685c70892edef264ca21a`. It combines RGB MSE with rounded limited-range-luma BEF and retains fractional analytical pair counts for nonmultiple dimensions.

If published and local JPEG rows differ, investigate encoder, channel, sampling, reference, and metric definitions. Do not select a metric simply because its value resembles the published number. A calibration mismatch does not by itself prove the QAMR scores are numerically wrong. Keep the declared local protocol and reproduce baselines under it, or define and apply a justified revised protocol consistently.

If calibration is interrupted, it can resume without redoing completed, hash-verified groups:

```bash
run_dir="$(cat latest_run.txt)"
python -u jpeg_calibration.py \
  --data-root "$HOME/jpeg_artifact/data/val_datasets" \
  --benches LIVE1,BSDS500,Urban100 --qfs 10,20,30,40 \
  --out "$run_dir/calibration" --resume
```

The resume operation refuses changes in input inventory, metric source, or codec environment. The default free-space reserve is 256 MiB. It stops before exhausting the drive and never deletes prior research results.

## Experiment 3: paired LIVE1 baseline comparison

After checking that calibration completed:

```bash
bash run_paired_live1.sh
```

This runs FBCNN, JDEC, and QAMR on all 29 LIVE1 images at QFs 10, 20, 30, and 40, using those exact saved JPEG bytes. Existing repositories and weights are used; none are downloaded. Each repository runs in a separate process to prevent `models` import collisions. The baseline adapters are preserved from the script that successfully produced the author's three-image comparison.

JDEC uses the existing local encoder factory, float-before-dequantization, and luma-grid padding to multiples of 14 with matching chroma padding. No image is resized or silently omitted. GPU/adapter failures stop the experiment with logs rather than yielding a partial dataset mean. Model source and checkpoint hashes are recorded, and changed inputs or model files invalidate a resumed run.

Outputs include `paired_live1_qf10_40/paired_scores.csv`, `summary.csv`, logs, and lossless restorations. The following analysis records the mean paired differences and pointwise 95% BCa bootstrap intervals for RGB PSNR, RGB SSIM, and local PSNR-B. Pairing requires identical image, JPEG, reference, and protocol identities. Intervals resample images conditional on the trained checkpoints; they do not estimate training-seed variability.

To extend the same experiment to all prepared test settings:

```bash
run_dir="$(cat latest_run.txt)"
python -u paired_benchmark.py \
  --manifest "$run_dir/calibration/manifest.json" \
  --benches LIVE1,BSDS500,Urban100 --qfs 10,20,30,40 \
  --methods FBCNN,JDEC,QAMR --out "$run_dir/paired_all" --resume
python -u paired_analysis.py --csv "$run_dir/paired_all/paired_scores.csv" \
  --out "$run_dir/paired_all_analysis"
```

Full-resolution JDEC/FBCNN may exceed GPU memory on larger Urban100 images. A failure is not permission to crop, resize, or skip cases. Any baseline-specific memory strategy must be documented before treating its scores as a full-dataset comparison. Include EARN by adding it to `--methods`; it is optional for the requested paired baseline experiment.

## Experiment 4: controlled retrained ablations

`retrain_ablation.py` defines three models at each of two or more seeds:

1. A newly trained full reference.
2. `offsets_off`, which replaces both offset modules with identity coefficient paths.
3. `conditioner_mlp`, which replaces only the global 138-input spline conditioner. Offset spline predictors remain unchanged.

The conditioner KAN has 408,576 parameters. Its 138 → 1530 → 128 GELU-MLP replacement has 408,638, a difference of 62 parameters, about 0.0152%. Common parameters begin with identical initialization within each seed, and data-order/crop randomness is reset consistently. Trainable parameter counts, initialization hashes, actual configuration, source hashes, and selection scores are saved.

All new variants use the corrected raster-packed QC masks. The auxiliary chroma center remains 0.5. Consequently, the new full model is a required experimental reference; subtracting these results from the old checkpoint alone would confound training protocols.

Training requires explicit `--epochs` and `--lr`. The package does not invent the missing base-training schedule. The reviewed fine-tuning defaults are not an established from-scratch training budget. Agree a new controlled schedule or recover the actual base schedule before launching the full six-run comparison.

Use `--plan` with your chosen schedule to inspect the run matrix without importing PyTorch or starting training. Scratch training is the default. `--initialization checkpoint --init-checkpoint ...` is available, but it is labeled adaptation: a newly initialized MLP and an inherited pretrained KAN have different histories, so this is not a clean from-scratch architecture test.

Execution requires `--overlap-report` from a complete audit without exact overlap. Near-duplicate candidates still require review. The source inventory is verified against the real training loader. Kodak24 validation crops select checkpoints; test results never select an epoch. The original source files and weights are not overwritten.

The six-run experiment requires more disk space than the workstation's recently reported free capacity. A 4 GiB reserve is required by default before and during training. Use a real writable destination with sufficient space. No disk cleanup or drive formatting is performed by this package.

After training finishes, `evaluate_retrained.py` loads each architecture with strict matching and evaluates its selected checkpoint on the saved JPEG manifest. It writes per-image scores, per-seed dataset means, between-seed standard deviations, and separate within-seed image-bootstrap intervals. A crop-validation PSNR is never substituted for a full-image test PSNR.

## Evidence and manuscript status

`PENDING_TEXT_EDITS.md` lists the targeted revisions to apply after the experiments. The current LaTeX, PDF, tables, and claims remain unchanged by these tools. No submission has been made.

`TEST_STATUS.json` and `local_test_log.txt` distinguish executed synthetic tests from unavailable real-data/GPU experiments. The synthetic fixtures and stub workers are confined to the tests and are not scientific model results.
