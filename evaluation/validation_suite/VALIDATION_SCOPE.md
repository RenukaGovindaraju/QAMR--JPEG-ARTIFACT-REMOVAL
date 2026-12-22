# Validation Scope and Experimental Evidence

## Historical software validation

TEST_STATUS.json records the software-validation
activities performed on 18 November 2026.

All 16 unit tests passed. These tests cover synthetic
inputs, CPU model checks, checkpoint compatibility
and evaluation infrastructure.

These historical software checks are distinct from
the subsequent GPU benchmark experiments.

## Final experimental evaluation

The completed experimental archive includes:

- 329 benchmark images from LIVE1, BSDS500 and Urban100.
- 1,316 primary image-quality-factor cases.
- 5,264 primary scored outputs covering four methods.
- Eight metrics per scored output.
- 258 additional QF5 scored outputs.
- 116 native JDEC evaluation outputs on LIVE1.
- 14 fixed-weight intervention variants on LIVE1 QF10,
  comprising 406 scored outputs.
- Paired image-level bootstrap statistics.
- Verified per-image quantitative results.
- Native JDEC visual comparisons for three selected
  LIVE1 images.

## Interpretation

The primary benchmark uses matched JPEG inputs for
decoded JPEG, FBCNN, EARN and QAMR.

Native JDEC follows its own preprocessing protocol
and is reported separately.

The fixed-weight interventions assess the sensitivity
of the evaluated checkpoint. They are not independently
retrained architectural ablations.

Historical training-data membership and training-test
overlap have not been fully established. The complete
original training pipeline has not been independently
reproduced.

The final experimental results are available in the
results/ and paper_results/ directories.
