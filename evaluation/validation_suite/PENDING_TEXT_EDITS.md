# Targeted revisions after validation

The manuscript is intentionally not rewritten in this package. No new experiment has been represented as completed on the author's real datasets.

## Changes already justified by the code

- Specify one FiLM projection per restoration block and a common conditioning vector shared across restoration blocks.
- Explain that a zero missing-neighbor vector produces a difference of minus the center vector.
- Distinguish original H,W from padded Hp,Wp. Coefficient grids use Hp/8 × Wp/8 and Hp/16 × Wp/16; scoring uses H × W.
- Preserve the correct logarithm and ReLU parentheses in Equations 19 and 20.
- Describe the existing small visual set as three qualitative examples.
- Use “local PSNR-B implementation” unless adding a verified implementation attribution. Remove the unused CoDI-IQA sentence.
- Add explicit input information for every comparator. QAMR receives coefficients, tables, decoded pixels, and supplied QF. QGAC/JDEC must not be grouped with pixel-only models. “Blind” has different conventions in this literature; state actual inputs.
- Keep locally measured PSNR-B separate from external published values unless implementation equivalence is established.
- Preserve the fixed-weight intervention interpretation. A zero-conditioning test does not establish KAN-versus-MLP superiority.
- Tiled QAMR inference clamps each tile before weighted merging in the existing evaluator. Describe that step as well as final uint8 rounding.

## Results-dependent changes

1. Fill the training section from the audit AND original provenance records. Current file counts do not supply dataset source names, original training epochs/LR, checkpoint lineage, augmentation history, or historical exclusion of benchmark images. These require records from the actual training run.
2. Add the measured local decoded-JPEG rows. Diagnose mismatches rather than choosing metrics to reproduce a target number.
3. Replace or supplement the three-image contribution sentence with complete paired LIVE1 results only after the GPU run succeeds. Report exact split count, checkpoint identity, mean paired differences, and confidence-interval method.
4. Replace inference-only novelty arguments with the new full-reference, offsets-off, and conditioner-MLP training comparisons. State whether they are scratch-trained or adaptations, and report each seed.
5. Replace audit-style language with ordinary methods language once the facts are established. Do not replace a missing fact with a plausible training claim.
6. Keep genuine scope limits in Discussion. Put experiment completeness, variant definitions and reproducibility details in Protocol/Results. Unresolved material limitations still require disclosure.
7. Add confirmed author list, affiliations, email, code/data availability, and actual funding/acknowledgements. Do not invent a public repository URL or a “no funding” declaration.
8. Add and distinguish close work, especially Ouyang and Chen's coefficient-recovery transformer, SwinIR and IJCN. Cite jpegio and the actual JPEG codec used by the recorded OpenCV build.

## Timing correction to the feedback

The latest PSNR-B-enabled logs already support the manuscript's end-to-end ranges:

| Split | Totals at QF10,20,30,40 (seconds) | Seconds/image |
|---|---|---|
| LIVE1, 29 images | 69.3, 66.7, 66.2, 66.6 | 2.28–2.39 |
| BSDS500, 200 images | 211.9, 211.0, 203.5, 207.1 | 1.02–1.06 |
| Urban100, 100 images | 570.7, 568.2, 567.0, 567.4 | 5.67–5.71 |

Do not replace these with ranges pooled from different executions. New runners record their own timings, which include loading/data/export overhead and are not isolated forward-pass latency.

## Existing FBCNN evidence

The earlier complete LIVE1 QF10 FBCNN log gives mean RGB PSNR 27.772729 dB. The final QAMR mean is 28.006614 dB, a difference of 0.233885 dB. That is more evidence than three selected images. Recover its input/source records before presenting it as a protocol-matched comparison. The new shared-JPEG runner creates that traceability directly.

## Decision rules

- An exact/current archive overlap requires investigation of the model's actual training membership. A current archive scan alone does not prove historical membership.
- Confirmed training/test overlap compromises held-out interpretation for the affected benchmarks. Retrain on clean training data, or explicitly report a different filtered evaluation split. Keep the original test counts only when all original test images are evaluated.
- pHash candidates need inspection; no detected match is not a mathematical proof of independence.
- A JPEG-row mismatch is a protocol diagnostic. Fix a demonstrated implementation error and reevaluate consistently; avoid metric selection based on resemblance to published scores.
- Positive image-bootstrap intervals do not establish robustness to training seeds or prove architecture novelty.
- Evidence should determine claims. The experiment package does not promise acceptance at any named journal and does not submit or publish the manuscript.
