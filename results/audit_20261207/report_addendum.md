## 14. Independent audit and subsequent exploratory analyses

The full audit is in [PROJECT_AUDIT.md](PROJECT_AUDIT.md), with numerical comparisons in [BASELINE_COMPARISON.md](BASELINE_COMPARISON.md) and executed checks in [FINAL_VERIFICATION.md](FINAL_VERIFICATION.md). Historical tables above remain unchanged.

The selected checkpoint's test mIoU was reproduced to within 0.000036. The app now binds sample scores to the exact image, handles EXIF and oversized dimensions, excludes padding from measurements, reports insufficient support, and supports model/error/measurement comparisons. CPU inference and browser downloads were exercised.

MASD's median sclera area fraction is 0.1079, compared with UBIPr's 0.0080. A fixed half-scale framing intervention improves the already-observed MASD result but damages UBIPr validation performance:

| dataset                 | variant           |    n |   sclera_iou |   iris_iou |   sclera_dice |
|:------------------------|:------------------|-----:|-------------:|-----------:|--------------:|
| MASD exploratory        | baseline          | 2584 |       0.1458 |   nan      |        0.2217 |
| MASD exploratory        | half_scale        | 2584 |       0.3794 |   nan      |        0.5332 |
| MASD exploratory        | two_scale_average | 2584 |       0.1873 |   nan      |        0.2799 |
| UBIPr validation sample | baseline          |  256 |       0.7533 |     0.8927 |        0.8499 |
| UBIPr validation sample | half_scale        |  256 |       0.3082 |     0.7775 |        0.4126 |
| UBIPr validation sample | two_scale_average |  256 |       0.5800 |     0.8792 |        0.6994 |

This is a diagnostic experiment about framing, not a deployed improvement or an untouched external test. Scale-aware training and independent camera/domain validation are the most justified next research steps.

With the 100-pixel support rule, 1508 of 1560 test images have valid paired colour values. On exactly these same images, the original and corrected means are identical; the change in overall correlation comes from exclusions. The colour feature is explicitly non-diagnostic. See the Bland-Altman and contamination plots in BASELINE_COMPARISON.md.

Consistent-session predicted-mask matching gives AUC 0.7166 and EER 0.3389. The unmasked-box control gives EER 0.3694; it does not explain the predicted-mask advantage. Generic feature sensitivity, annotation and crop geometry remain unresolved. These results do not support deployment as authentication.

Early-stopping patience equals the epoch cap, so it was effectively inactive. Two seeds cannot establish broad statistical significance. Subject bootstrap results are conditional on the trained models. The modest gain of the larger model does not isolate pretraining from capacity.

## 15. System architecture

```mermaid
flowchart LR
  A[RGB single-eye upload] --> B[Orientation and limits]
  B --> C[Aspect padding and resize]
  C --> D[Checkpoint-specific input and ImageNet normalisation]
  D --> E[U-Net family: three logits]
  E --> F[Softmax, argmax, optional cleanup]
  F --> G[Unpad masks, display and exports]
  C --> H[Original colours and glare mask]
  F --> I[Valid sclera support]
  H --> I
  I --> J[Uncalibrated SRI and LAB]
  F --> K[Original-resolution masked iris crop]
```

## 16. Conclusion and future scope

The project demonstrates semantic segmentation, preprocessing, transfer learning, controlled ablation, metric design, domain-shift analysis and a tested local application. Negative attention/preprocessing findings and poor external generalisation are legitimate results. The strongest next step is a controlled framing/augmentation study with new independent data, not a diagnostic dashboard or a production biometric claim. The native crop, mask and colour outputs remain useful research demonstrations within the supported input setting.

## References verified during the audit

- Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015): https://arxiv.org/abs/1505.04597
- Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas* (2018): https://arxiv.org/abs/1804.03999
- He et al., *Deep Residual Learning for Image Recognition* (2015 preprint; CVPR 2016): https://arxiv.org/abs/1512.03385
- Telea, *An Image Inpainting Technique Based on the Fast Marching Method* (2004), author project page: https://webspace.science.uu.nl/~telea001/Shapes/Inpainting

These are method references, not matched-protocol performance comparisons or evidence of medical validity.

