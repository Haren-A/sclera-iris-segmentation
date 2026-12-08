# Baseline versus audited project

## Same-protocol segmentation

| Metric               |   Original |   Audited deployment | Interpretation                                   |
|:---------------------|-----------:|---------------------:|:-------------------------------------------------|
| Foreground mIoU      |     0.8002 |               0.8002 | Same 2 seeds/checkpoints; no segmentation change |
| Foreground mean Dice |     0.8688 |               0.8688 | Same 2 seeds/checkpoints; no segmentation change |
| Sclera IoU           |     0.7376 |               0.7376 | Same 2 seeds/checkpoints; no segmentation change |
| Iris IoU             |     0.8643 |               0.8643 | Same 2 seeds/checkpoints; no segmentation change |

The deployed seed-0 checkpoint has foreground mIoU 0.800592; this differs from the two-seed mean above. Full reproduction agrees within the tolerance recorded in FINAL_VERIFICATION.md. No checkpoint or historical result table was replaced.

## Exploratory framing intervention

| dataset                 | variant           |    n |   sclera_iou |   iris_iou |   sclera_dice |
|:------------------------|:------------------|-----:|-------------:|-----------:|--------------:|
| MASD exploratory        | baseline          | 2584 |       0.1458 |   nan      |        0.2217 |
| MASD exploratory        | half_scale        | 2584 |       0.3794 |   nan      |        0.5332 |
| MASD exploratory        | two_scale_average | 2584 |       0.1873 |   nan      |        0.2799 |
| UBIPr validation sample | baseline          |  256 |       0.7533 |     0.8927 |        0.8499 |
| UBIPr validation sample | half_scale        |  256 |       0.3082 |     0.7775 |        0.4126 |
| UBIPr validation sample | two_scale_average |  256 |       0.5800 |     0.8792 |        0.6994 |

Fixed half-scale content with replicated borders and an inverted probability map improves MASD but substantially harms the preselected 256-image UBIPr validation sample. Averaging the two scales also harms validation. Neither is deployed. MASD was already observed; these are exploratory results, not a new untouched test. No iris score is defined on MASD.

![Framing examples](results/audit_20261207/framing_examples.png)

## Colour analysis

Support rule: exclude padding and glare; require at least 100 usable pixels at model resolution. Of 1560 test images, 1508 have valid paired readings and 52 are excluded. SRI correlation 0.941331, MAE 0.004437, bias -0.001438. Descriptive agreement limits: [-0.02381946189603583, 0.020943643218434935].

On the identical 1508 images, baseline and corrected SRI metrics are identical: r=0.941331, MAE=0.004437. The slightly higher correlation versus the full historical cohort is a selection effect, not demonstrated measurement improvement. The median-SRI control has MAE 0.003380, but lower correlation 0.934113; it remains exploratory. App exposure/confidence/glare gating can suppress additional readings and is not applied to this scientific comparison.

![Colour agreement and contamination](results/audit_20261207/colour_analysis.png)

## Matching controls

| source            |    auc |    eer |   images |   subjects |   genuine_pairs |   impostor_pairs |
|:------------------|-------:|-------:|---------:|-----------:|----------------:|-----------------:|
| gt_mask           | 0.6669 | 0.3682 |     1543 |         39 |            5760 |           435852 |
| pred_mask         | 0.7166 | 0.3389 |     1543 |         39 |            5760 |           435852 |
| unmasked_pred_box | 0.6788 | 0.3694 |     1543 |         39 |            5760 |           435852 |

Both genuine and impostor pairs now cross sessions; opposite eyes of the same person remain excluded. The original asymmetric protocol is preserved in results/matching.json. Predicted-mask performance remains weak, and unmasked predicted bounding boxes are worse. This control does not isolate annotation noise, mask geometry, crop alignment or feature sensitivity. Pair counts are not independent sample counts. No authentication threshold was deployed.

## Comparable inference benchmark

| config        | device   |   params |   checkpoint_mib |   median_ms |   p95_ms |   peak_cuda_mib |   batch |   warmup |   repeats |   cpu_threads |
|:--------------|:---------|---------:|-----------------:|------------:|---------:|----------------:|--------:|---------:|----------:|--------------:|
| unet_raw      | cuda     |  1942611 |           7.4525 |      6.9470 |  10.3465 |        148.2896 |       1 |        3 |        10 |             4 |
| unet_raw      | cpu      |  1942611 |           7.4525 |     62.0762 |  64.1128 |        nan      |       1 |        3 |        10 |             4 |
| unet_prep     | cuda     |  1942611 |           7.4525 |      4.0235 |   4.8072 |         41.2725 |       1 |        3 |        10 |             4 |
| unet_prep     | cpu      |  1942611 |           7.4525 |     61.5261 |  68.7216 |        nan      |       1 |        3 |        10 |             4 |
| attunet_raw   | cuda     |  1975983 |           7.6038 |      6.4001 |   6.9021 |        104.1099 |       1 |        3 |        10 |             4 |
| attunet_raw   | cpu      |  1975983 |           7.6038 |     78.2166 |  84.9209 |        nan      |       1 |        3 |        10 |             4 |
| attunet_prep  | cuda     |  1975983 |           7.6038 |      6.9090 |   8.8395 |         52.9136 |       1 |        3 |        10 |             4 |
| attunet_prep  | cpu      |  1975983 |           7.6038 |     69.2896 |  83.3207 |        nan      |       1 |        3 |        10 |             4 |
| resunet34_raw | cuda     | 24436659 |          93.3699 |      9.4042 |  13.1868 |        312.6265 |       1 |        3 |        10 |             4 |
| resunet34_raw | cpu      | 24436659 |          93.3699 |    156.8357 | 176.1343 |        nan      |       1 |        3 |        10 |             4 |

Batch 1, 288x416, three warm-ups, ten timed forwards, CUDA synchronisation, bf16 on GPU and fp32 on CPU with four threads. Timing excludes preprocessing/normalisation and encoding. Peak CUDA allocation includes warm-up/workspace effects and is not whole-process reserved memory. Runs are sequential, so laptop thermal state can differ. No comparable historical batch-1 benchmark exists; do not interpret these as a speedup claim. The ResNet34 model has 24,436,659 parameters versus 1,942,611 for scratch U-Net.

## Uncertainty

The paired ResNet34-minus-U-Net subject-macro difference is 0.008314, with a 2,000-draw percentile interval [0.006349472450096305, 0.010350508719063345]. Subjects receive equal weight after averaging the two seeds per image; these are not the original image-weighted headline scores. This interval is conditional on the trained checkpoints and does not quantify seed-population uncertainty.

## Application and tests

Baseline: 20 tests recorded as passing. Audited: 37 tests in the complete verification, including CPU fallback and comparison checkpoints; 45 screenshots; 0 console errors. Added upload safeguards, measured-region and error overlays, Dice, checkpoint comparison, meaningful suppression reasons, original-resolution crop exports, and validated image/JSON downloads. Generalisation and biometric accuracy remain limitations.
