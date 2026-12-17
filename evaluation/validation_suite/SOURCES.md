# Implementation and protocol sources

- The exact local PSNR-B implementation is preserved from `psnrb_implementation.txt`, supplied with the paper's quantitative/visual records. Its SHA-256 is recorded in README and tested.
- RGB/Y PSNR and RGB SSIM are extracted, without formula changes, from the supplied `benchmark_qamr_recheck.py`.
- The baseline worker is preserved from `run_visual_single_jpeg.py`, which the author successfully executed for the three-image FBCNN/JDEC/EARN/QAMR comparison. Full-dataset GPU execution remains to be done on the workstation.
- The QAMR architecture, dataset and loss source files are supplied research sources. The corrected raster-axis helper is included only for the clearly labeled new training protocol.
- Published JPEG calibration rows are factual entries transcribed from Table 1 of S. Liu et al., “Hierarchical quality-aware guidance for blind JPEG artifacts removal,” JVCIR 118, 104818, 2026, DOI https://doi.org/10.1016/j.jvcir.2026.104818 . They are not local measurements.
- ImageHash reference construction and transformation limitations: https://github.com/JohannesBuchner/imagehash . The independent DCT-hash implementation was checked against ImageHash 4.3.2 on synthetic fixtures; ImageHash is not required by the workstation scripts.
- SciPy bootstrap API and paired resampling: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html . Differences are formed within image pairs before resampling.
- FBCNN official repository: https://github.com/cszn/FBCNN .
- JDEC official repository: https://github.com/WooKyoungHan/JDEC .
- PyTorch interpolation reproducibility note: https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.interpolate.html . CUDA interpolation backward can be nondeterministic; seed control is not described as a bitwise guarantee.

No third-party weights or benchmark/training images are included. No synthetic test output is a scientific restoration result.
