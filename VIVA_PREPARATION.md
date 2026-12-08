# Viva preparation — Team 37

## Simple explanation and 30-second introduction

We teach a network to colour each pixel of a single-eye photograph as background, sclera or iris. We compare five model configurations using people separated between training and testing. The masks support an experimental sclera colour reading and an iris-crop similarity experiment. Our main result is reliable segmentation within the supplied UBIPr setting, with a substantial limitation on close-up MASD images. These are neither disease diagnoses nor secure identity checks.

## Two-minute technical explanation

The input is an RGB photograph. We preserve its aspect ratio by padding and resize it to 288 by 416. Dataset values 85 and 170 become iris and sclera; eyebrow and unlabelled regions become background. Training uses subject-disjoint splits, joint geometric augmentation, colour jitter, ImageNet normalisation, and a half-Dice, half-cross-entropy objective. We compare scratch U-Net, Attention U-Net, their glare/CLAHE variants, and a pretrained ResNet34 encoder U-Net, with two seeds each.

Validation scores choose checkpoints, the model family, seed and post-processing. The selected checkpoint uses raw colours after resizing and normalisation. We evaluate foreground IoU and Dice per image. Colour analysis uses original resized colours, excludes glare and padding, and requires sufficient sclera pixels. The iris crop masks out non-iris pixels and feeds a generic pretrained feature extractor for a feasibility experiment.

The audit independently checked files, cache samples, saved checkpoints, numerical tables, CPU/GPU inference and the browser. A fixed framing intervention improved MASD while damaging UBIPr validation performance, so it was not deployed. This is useful negative evidence: a single scale correction does not solve domain generalisation.

## Numbers to remember

These figures come from the saved experiment outputs, not from an individual demo image. IoU and Dice below are on a 0–1 scale.

| Item | Value | Qualification to say aloud |
|---|---|---|
| UBIPr data | 11,018 image/mask pairs | 7,754 training, 1,704 validation, 1,560 test images |
| Subject split | 183 / 39 / 39 | Both eyes of each person stay in one split |
| Training budget | 5 configurations × 2 seeds × 15 epochs | Ten runs; this does not establish convergence or broad seed significance |
| Selected model | ResNet34 U-Net, raw input, seed 0 | Selected using validation; post-processing is off |
| Selected model family test mIoU | 0.8002 ± 0.0006 | Mean ± sample standard deviation across two seeds |
| Deployed checkpoint test mIoU | 0.8006 | Seed 0 only; distinguish it from the two-seed mean |
| Selected model family mean Dice | 0.8688 | Two-seed foreground mean; not pixel accuracy |
| Sclera / iris IoU | 0.7376 / 0.8643 | Two-seed means without post-processing |
| Scratch U-Net raw test mIoU | 0.7919 | ResNet34 gain is about 0.83 percentage points; capacity also differs |
| MASD sclera IoU | 0.1458 | External-domain baseline, 2,584 usable images |
| Half-scale framing | MASD 0.3794; UBIPr validation 0.3082 | UBIPr baseline was 0.7533 on the same 256-image sample; not deployed |
| Paired SRI correlation | 0.9413 on 1,508 images | 52 excluded; original and corrected values agree on this same cohort |
| Cross-session matching EER | 33.89% | Predicted-mask control, 39 subjects; too weak for authentication |

Sources: [ablation table](results/ablation.csv), [selected checkpoint](results/best_model.json), [split counts](results/split_stats.md), and [audit comparisons](BASELINE_COMPARISON.md). If asked for more precision, consult these files rather than guessing.

## Workflow

```mermaid
flowchart LR
  A[Single-eye RGB photo] --> B[Validate orientation and dimensions]
  B --> C[Aspect padding and resize]
  C --> D[Checkpoint-specific enhancement and normalisation]
  D --> E[Three-class segmentation logits]
  E --> F[Softmax and argmax]
  F --> G[Optional class-wise cleanup]
  G --> H[Unpad and display masks]
  C --> I[Original colours and glare mask]
  G --> J[Sclera support and quality checks]
  I --> J
  J --> K[Non-diagnostic colour indices]
  G --> L[Iris mask mapped to original photo]
  L --> M[Masked crop and experimental features]
```

The scratch networks have four downsampling stages, widths 16/32/64/128/256, transpose-convolution upsampling and concatenated skip connections. Attention gates weight each skip using encoder and coarser decoder features. The ResNet34 encoder model uses the segmentation-models-pytorch decoder, so its architecture and capacity differ as well as its pretraining.

## Questions and defensible answers

1. **What is semantic segmentation?** Assigning a class to every pixel. Detection usually predicts object boxes and categories.
2. **What are the classes?** Background, sclera and iris. The supplied iris annotation excludes the pupil.
3. **Did you invent U-Net?** No. Our contribution is implementation, controlled comparison, auditing and integration for this task.
4. **Why U-Net?** Its encoder learns context while its decoder and skip connections retain spatial detail.
5. **What do skip connections do?** Concatenate higher-resolution encoder features with decoder features.
6. **How does Attention U-Net differ?** An additive gate computes a spatial weight for each skip before concatenation.
7. **Did attention improve the results?** Effects were small in these two seeds. A more complex mechanism need not help this dataset.
8. **What is ResNet34?** A convolutional encoder using residual connections that learn changes relative to an identity path.
9. **What is transfer learning?** Starting from features learned on another dataset, here ImageNet, then training for segmentation.
10. **Can you attribute the gain solely to pretraining?** No. The encoder, decoder and parameter count also differ.
11. **Why subject-wise splitting?** Images of the same person's eyes are related. Image-random splitting could leak identity and appearance.
12. **How are left and right eyes handled?** Both stay with the person's split. Matching defines genuine pairs using the same person and same eye.
13. **How were duplicates checked?** File and decoded-pixel hashes plus a conservative dHash screen across splits. A screen cannot prove absence of all near duplicates.
14. **Why do masks use nearest-neighbour interpolation?** Class IDs must remain discrete; linear interpolation invents labels.
15. **Why pad instead of stretch?** Stretching changes eye geometry. Padding preserves the input aspect ratio.
16. **Why exclude padding from colour analysis?** Replicated border pixels are synthetic observations and can bias an average.
17. **What is glare detection?** A conjunction of near-saturation, local brightness detected by a white top-hat, and small connected components.
18. **Why not use brightness alone?** Legitimate sclera is bright. A brightness-only rule can erase the region being studied.
19. **What is a white top-hat?** The image minus its morphological opening, emphasising small bright structures.
20. **What does inpainting do?** Fills selected glare pixels from surrounding image information; it does not recover measured hidden texture.
21. **What is CLAHE?** Contrast-limited adaptive histogram equalisation applied to local tiles; here only the LAB lightness channel is changed.
22. **Why are original colours retained?** Enhancement changes the values being measured, so diagnostic-style colour indices must not use the enhanced image.
23. **Why is enhancement disabled for the selected model?** It is a raw-input checkpoint. The Model 5 choice used U-Net validation as a proxy; this is not a ResNet34 preprocessing ablation.
24. **What does cross-entropy optimise?** Pixel-wise classification likelihood, penalising low probability for the correct class.
25. **What does Dice loss optimise?** Soft overlap, averaged across the three classes over the batch. It reduces background dominance relative to unweighted pixel loss alone.
26. **Is the background excluded from training loss?** No, it contributes to both loss terms. Headline evaluation averages foreground classes only.
27. **Define IoU and Dice.** IoU is TP/(TP+FP+FN); Dice is 2TP/(2TP+FP+FN).
28. **Define precision and recall.** Precision is TP/(TP+FP); recall is TP/(TP+FN). Undefined denominators remain undefined in the summaries.
29. **What happens when a class is absent?** If absent in both prediction and truth, IoU/Dice are undefined and excluded. A false predicted region against empty truth scores zero.
30. **Why not headline pixel accuracy?** Most pixels are background, so high accuracy can conceal poor sclera segmentation.
31. **Are averages global pixel scores?** No. Scores are computed per image and then averaged. Means over seeds are a separate aggregation.
32. **How is a checkpoint selected?** Highest validation foreground mIoU. Test labels do not choose the saved baseline checkpoint.
33. **Does early stopping help here?** Patience 15 with a maximum of 15 epochs is effectively inactive. The epoch cap controls training.
34. **Why only two seeds?** Compute/time limits. They show some variability but cannot establish robust seed-population significance.
35. **What does the subject bootstrap measure?** Sampling uncertainty over the 39 test subjects for these fixed trained models. It does not represent all possible training seeds.
36. **What is mixed precision?** Some network operations run in bf16 or fp16 while sensitive loss arithmetic stays float32. fp16 training requires gradient scaling.
37. **Why is CUDA synchronisation needed for timing?** GPU work is asynchronous; unsynchronised wall-clock measurements can omit actual computation.
38. **Why did MASD fail?** Its sclera occupies much more of the image. Scale interventions support framing as one cause; lighting, cameras and annotation protocols remain possible contributors.
39. **Why not deploy the better MASD framing?** The same intervention damaged UBIPr validation performance, and MASD was already observed. It is exploratory evidence, not an independently validated replacement.
40. **Can MASD train the iris class?** Its binary labels do not specify iris. Treating all non-sclera pixels as negative iris supervision would be wrong.
41. **What is SRI?** The mean red-channel share R/(R+G+B) over usable sclera pixels, with a protected denominator.
42. **Does high SRI diagnose disease?** No. Camera white balance, lighting, pigmentation and segmentation contamination affect it, and there are no clinical labels.
43. **What do LAB a* and b* mean?** Red-green and yellow-blue colour coordinates. OpenCV's 8-bit offsets are removed by subtracting 128.
44. **Why suppress some colour readings?** Very few pixels, severe exposure, poor region confidence or extensive glare can produce misleading averages. These are engineering safeguards, not validated clinical thresholds.
45. **Why did colour correlation increase after the audit?** The support rule changed the included sample set. On the same 1,508 images, baseline and corrected values are identical; no accuracy gain is claimed.
46. **What does Bland-Altman analysis show?** Difference versus average, including mean bias and descriptive limits of agreement. Repeated images per subject mean points are not independent clinical evidence.
47. **What is EER?** The operating point where false acceptance and false rejection rates are approximately equal. The implementation uses the closest empirical ROC point.
48. **Why is matching weak?** Small irises, generic ImageNet embeddings, no iris-specific normalisation and challenging acquisition conditions.
49. **What does the unmasked control tell you?** Unmasked predicted bounding boxes performed worse under the same cross-session protocol. This does not isolate every possible reason predicted masks outperform GT crops.
50. **Are millions of pairs millions of independent samples?** No. Pairs share images and only 39 subjects; pair count exaggerates independent evidence.
51. **Can the app reject every non-eye image?** No. It has heuristics, not a validated eye detector. A confident segmentation can still be wrong.
52. **Why show confidence if it is uncalibrated?** It describes network certainty and helps inspect a result, but is labelled separately from correctness or clinical reliability.
53. **Why FastAPI instead of Streamlit?** The master prompt requested a hand-built application; the deviation is documented and preserves the brief's functional requirements.
54. **What would you improve next?** A controlled scale-augmentation experiment and a genuinely independent, consented camera/domain holdout, before adding more architecture complexity.
55. **Is the project finished scientifically?** It is a defensible undergraduate segmentation study and demo. Generalisation, calibration, clinical validity and reliable authentication remain outside demonstrated capability.
56. **Why can a visibly red eye produce a low reading?** The index measures only predicted sclera pixels. A tested external close-up was segmented incorrectly: grey iris pixels were labelled sclera and the red side regions were missed, producing SRI 0.3423. The app now suppresses colour readings when its existing iris-fragmentation check fires, but this does not repair the mask or catch every failure. Inspect the overlay and present this as a domain-generalisation limitation.

Both members should practise the sequence in `DEMO_CHECKLIST.md`, explain one failure without blaming the dataset automatically, and distinguish a measured result from a hypothesis.
