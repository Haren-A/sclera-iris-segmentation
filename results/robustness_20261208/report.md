# Close-up robustness follow-up — 8 December 2026

The original close-up returned a low colour reading because the predicted sclera lay inside the iris and missed the red side regions. The fragmentation safeguard withholds that reading, but does not repair the mask or establish correctness on other uploads.

## Completed baseline safeguard audit

IoU below 0.5 is a descriptive error bin, not an inference threshold or a clinical label.

| Dataset | Images | Readings accepted | Accepted with sclera IoU < 0.5 | Mean accepted sclera IoU |
|---|---:|---:|---:|---:|
| UBIPR | 1704 | 1694 | 120 | 0.7456 |
| MASD | 2584 | 1278 | 1244 | 0.2478 |

Passing these engineering safeguards does not certify a correct measurement region. MASD was previously inspected and is not a new independent holdout.

## Frozen experiment

Warm-start each matched seed from its original ResNet34 checkpoint. Native control versus 50% native / 50% original-resolution eye crops; otherwise identical optimisation and GPU augmentation.

Context log-uniform 1.2..5.0 of annotated eye bounds; aspect uniform 1.0..1.8; centre jitter +/-4%. Labels locate training crops only.

All native validation images plus fixed subject-balanced close/medium panels. Close context=1.4 aspect=1.25; medium context=2.5 aspect=1.5. Checkpoint score=0.5*native mIoU+0.25*close mIoU+0.25*medium mIoU, prioritising the native-score floor.

Select using validation only. Require native-score floor and stress gain in both candidate seeds and compare with matched native controls. Expand to all validation stress images before deployment consideration.

No user photo, MASD image or UBIPr test image in training or checkpoint selection. Previously inspected test/MASD results remain exploratory, not fresh independent evidence. No clinical or universal correctness claim.

| Training mode | Seed | Epochs saved | Selected epoch | Status |
|---|---:|---:|---:|---|
| mixed | 0 | 8/8 | 7 | complete |
| native | 0 | 8/8 | 1 | complete |
| mixed | 1 | 8/8 | 8 | complete |
| native | 1 | 8/8 | 6 | complete |

Recorded epoch time: 1.33 hours (excludes startup and initial validation).

## Validation results

| Run | Native mIoU | Close mIoU | Medium mIoU | Selected epoch |
|---|---:|---:|---:|---:|
| baseline_seed0 | 0.8074 | 0.0727 | 0.7195 | 9 |
| mixed_seed0 | 0.8075 | 0.8198 | 0.8083 | 7 |
| native_seed0 | 0.8074 | 0.0991 | 0.7285 | 1 |
| baseline_seed1 | 0.8069 | 0.0659 | 0.7119 | 8 |
| mixed_seed1 | 0.8073 | 0.8096 | 0.8086 | 8 |
| native_seed1 | 0.8078 | 0.1649 | 0.7426 | 6 |

## Holdout results

| Run | Native mIoU | Close mIoU | Medium mIoU | Selected epoch |
|---|---:|---:|---:|---:|
| baseline | 0.8006 | 0.0637 | 0.6975 | 9 |
| mixed | 0.8014 | 0.8180 | 0.8014 | 7 |
| native | 0.7985 | 0.0927 | 0.7081 | 1 |

## Decision and limits

Evaluation workflow status: `complete_baseline_retained`.

Seed 0 qualifies under the frozen validation requirements. Qualification alone is not deployment or evidence of reliable arbitrary-upload measurement.
Selected checkpoint: `runs/robustness_20261208/mixed/seed0/best.pt`; SHA-256: `90a9cf325354d0293a64c407eacf2186649361f9e49eb58ed2eceb368adcca95`.

| Seed | Native mIoU change | Stress mIoU gain | Stress gain over control | Meets requirements |
|---|---:|---:|---:|---|
| 0 | +0.0001 | +0.4179 | +0.4002 | True |
| 1 | +0.0004 | +0.4202 | +0.3554 | True |

## Fixed-candidate safeguard audit

| Dataset | Sclera IoU, all images | Readings accepted | Accepted with sclera IoU < 0.5 |
|---|---:|---:|---:|
| UBIPR | 0.7450 | 1696 | 119 |
| MASD | 0.4910 | 2569 | 1103 |

## Saved failure-image review

Saved app display preview; may differ from original uploaded bytes through re-encoding.

Qualitative review after validation-only selection. No ground-truth mask or clinical grade. An available or higher colour reading does not prove correct segmentation or severity.

| Model | Colour available | SRI | Sclera pixels used |
|---|---|---:|---:|
| deployed_baseline | False | None | 969 |
| selected_candidate | True | 0.4211260069019489 | 1340 |

### Completed visual review

The baseline labels sclera inside the visible grey iris and predicts disconnected iris regions, including the pupil area. It misses the visible sclera on both sides. The fragmentation safeguard withholds colour measurements.

The candidate follows the visible iris much more plausibly as one region with a pupil opening. Its two predicted sclera patches lie beside the iris rather than inside it. However, large visible red sclera regions farther toward both corners remain labelled background; the measured patches cover only a subset of the visible sclera.

The candidate returns SRI 0.421126 from 1,340 pixels and passes the existing safeguards. The improved spatial placement is qualitative evidence of progress, but incomplete sclera coverage can bias the reading. A higher index and valid=true do not prove whole-eye correctness or severity. This saved preview has no ground-truth mask or clinical grade and may differ from the original upload through re-encoding.

Decision: Complete the experiment as evidence of improved framing robustness. Retain the baseline default app checkpoint; do not present the candidate as a resolved arbitrary-upload redness measurement system. New subject-separated real-camera evaluation and validated rejection remain future work.

## Subsequent launcher update

At the user's request, `run_app.bat` now loads the selected close-up candidate with an experimental notice. This supersedes the earlier baseline-retention decision for the batch launcher. Direct Python startup retains the original baseline default. The known measurement limitations remain. Actual batch startup, candidate identity, an upload and desktop/phone browser checks passed; see `launcher_verification/verification.json`.

The close/medium views use annotations to construct labelled framing stress tests. Deployment does not have annotations. These views do not substitute for new, subject-separated real-camera validation, calibrated rejection, or clinical redness labels.

Baseline evidence: `results/quality_gate_audit_20261208/`. Training protocol and logs: `runs/robustness_20261208/`. Full per-image evaluation: `results/robustness_20261208/`. This report generator does not change checkpoints, historical tables or the app selector.
