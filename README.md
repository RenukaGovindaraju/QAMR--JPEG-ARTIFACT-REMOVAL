<div align="center">

# QAMR

### Quantization-Aware Multidomain Restoration
### for Color JPEG Artifact Removal

**G. Renuka · S. Vidhusha**

Department of Computer Science and Engineering

Shiv Nadar University Chennai, India

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900)
![Task](https://img.shields.io/badge/Task-JPEG%20Restoration-blueviolet)
![Status](https://img.shields.io/badge/Status-Research%20Preview-orange)

[Overview](#overview) |
[Visual Results](#visual-results) |
[Benchmarks](#benchmark-results) |
[Pretrained Model](#pretrained-model) |
[Reproducibility](#reproducibility)

</div>

---

## Overview

QAMR is a bitstream-guided framework for color JPEG
artifact removal. It combines bounded directional
coefficient correction, complementary RGB and
frequency guidance, and compression-conditioned
multiscale residual restoration.

| Model parameters | Benchmark images | Main evaluation cases |
|:---:|:---:|:---:|
| 46.62 M | 329 | 1,316 |

The primary benchmark comprises 1,316 image-QF cases and 5,264 scored outputs. The additional QF5 evaluation covers 129 images from LIVE1 and Urban100, producing 258 scored JPEG and QAMR outputs and 2,064 metric entries. The manuscript's perceptual comparison uses QFs 5 and 10.

## Main Features

- Directional cubic B-spline coefficient prediction.
- Half-bin bounded intermediate coefficient correction.
- Auxiliary RGB reconstruction.
- Aligned frequency-domain guidance.
- Compression-conditioned spatial refinement.
- Full-image tiled inference.
- Checkpoint-linked experimental validation.

## Visual Results

### LIVE1 — Buildings — QF10

![Buildings](paper_results/visuals/native_comparison/Figure_5_buildings_QF10.png)

This example was reproduced using the evaluated QAMR
checkpoint and a shared JPEG input.

### Additional Diagnostic Examples

<details>
<summary>Caps</summary>

![Caps](paper_results/visuals/native_comparison/Figure_6_caps_QF10.png)

</details>

<details>
<summary>Carnivaldolls</summary>

![Carnivaldolls](paper_results/visuals/native_comparison/Figure_7_carnivaldolls_QF10.png)

</details>

Native JDEC evaluation reproduces the published LIVE1 RGB PSNR averages at QFs 10–40 to the reported precision. The visual comparisons use native JDEC preprocessing, whereas FBCNN, EARN and QAMR share identical JPEG inputs. Native JDEC comparisons are descriptive because its encoded inputs differ. Earlier shared-input adapter results are retained separately for diagnostic purposes.

## Benchmark Results

### LIVE1 — Local RGB PSNR (dB)

| Method | QF10 | QF20 | QF30 | QF40 |
|---|---:|---:|---:|---:|
| JPEG | 25.6916 | 28.0603 | 29.3655 | 30.2800 |
| FBCNN | 27.7727 | 30.1099 | 31.4298 | 32.3389 |
| QAMR | **28.0066** | **30.3509** | **31.7079** | **32.6345** |

These results originate from the existing local paired
LIVE1 evaluation. The complete diagnostic comparison
is retained in the results directory.

### LIVE1 — RGB SSIM

| Method | QF10 | QF20 | QF30 | QF40 |
|---|---:|---:|---:|---:|
| JPEG | 0.74334 | 0.82562 | 0.86145 | 0.88207 |
| FBCNN | 0.80212 | 0.86840 | 0.89688 | 0.91285 |
| QAMR | **0.81181** | **0.87546** | **0.90263** | **0.91769** |

## Diagnostic Ablation

![Ablation](assets/diagnostic_ablation_psnr.png)

Fixed-weight inference interventions measure the
trained model's sensitivity to individual guidance
paths. They are not independently retrained ablations.

## Pretrained Model

| Property | Specification |
|---|---|
| Architecture | QAMR v12 |
| Parameters | 46,621,525 |
| Base dimension | 128 |
| Stage depths | 6, 6, 8, 6, 6 |
| Compression descriptor | 138 |
| JPEG sampling | 4:2:0 |
| Inference tile | 192 |
| Tile overlap | 32 |
| Framework | PyTorch 2.7.1+cu118 |

Checkpoint:

`v12_etaexp_qc01_20261015_best.pth`

SHA-256:

`9e502437a6942a153456833baaf54188d37f629f7f75b1894fd750a467183726`

The evaluated pretrained QAMR checkpoint is publicly available under [release v0.1.0](https://github.com/RenukaGovindaraju/QAMR--JPEG-ARTIFACT-REMOVAL/releases/tag/v0.1.0).

## Evaluation Datasets

| Dataset | Images | Quality factors |
|---|---:|---|
| LIVE1 | 29 | 10, 20, 30, 40 |
| BSDS500 color test | 200 | 10, 20, 30, 40 |
| Urban100 | 100 | 10, 20, 30, 40 |

## Reproducibility

The evaluation protocol uses:

- Shared JPEG bitstreams.
- Strict QAMR checkpoint loading.
- Original-resolution metric calculation.
- Eight-bit RGB restoration outputs.
- Per-image results and dataset summaries.
- Checkpoint and input-file integrity verification.

## Repository Status

- [x] Original architecture collected.
- [x] Evaluated checkpoint checksum verified.
- [x] Original-environment single-image reproduction.
- [x] Existing paired LIVE1 results recovered.
- [ ] Clean-install reproduction.
- [ ] Final standalone inference interface.
- [x] Public checkpoint release.
- [ ] Final training provenance verification.

## Limitations

QAMR receives the JPEG bitstream and the supplied
encoder quality factor. The evaluated protocol uses
single-compressed color JPEG images with 4:2:0 sampling.

The historical training-mask implementation cannot
currently be established conclusively. Corrected
training controls must be distinguished from the
original evaluated checkpoint.

## Citation

Publication details will be updated after acceptance.

## Acknowledgments

This work builds upon research in JPEG coefficient
restoration, cubic B-spline networks, feature-wise
linear modulation and transformer-based restoration.

---

<div align="center">

**QAMR Research Implementation**

Shiv Nadar University Chennai

</div>

## Validation Scope

The historical software tests and subsequent experimental
evaluation are documented separately.

See [Validation Scope and Experimental Evidence](evaluation/validation_suite/VALIDATION_SCOPE.md).
