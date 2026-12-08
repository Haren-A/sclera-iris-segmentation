# Complete project and audit handoff for Claude

Prepared on **8 December 2026** from the current `cv_pro` workspace, its preserved baseline, source code, experiment outputs and progress records.

**Purpose:** Give Claude enough context to write the team's complete project report, including the original implementation, subsequent audit, corrections, additional experiments, verification, limitations and current application behaviour. This is a handoff document, not a new experimental run or the final university report.

## 1. Instructions to Claude before writing the report

The user describes the original project as approximately 80% completed with Claude before handing it to Codex for auditing and updates. Treat that as the user's description of the collaboration, not a measured percentage of code or effort.

The main project already existed before the independent audit. Do not attribute the original networks, dataset preparation, ten baseline training runs, initial downstream experiments or original FastAPI application to the audit. Equally, do not omit the later audit fixes and controlled robustness training from the final report.

Use three clearly separated stages:

1. **Original baseline study:** five configurations, two seeds each, 15 epochs per run, original results and application.
2. **Independent audit and corrections:** data/result verification, implementation fixes, app improvements and additional analyses; this initial stage did not retrain the models.
3. **Close-up failure follow-up:** a reported upload failure, a conservative measurement safeguard, four controlled fine-tuning runs, validation-based selection, external/qualitative review, and eventual experimental activation in the batch launcher.

This document reconstructs the work from evidence. The Git repository currently has **no commits**, so commit-by-commit authorship cannot be established. `audit_baseline_20261207/` supplies the before-audit snapshot. The recorded history comes mainly from `PROGRESS.md`, `DECISIONS.md` and saved results. Statements about previous visual inspections and test executions refer to those records unless explicitly described as a fresh check in Section 17.

For the final report:

- Keep the assigned title, but explain the actual proof-of-concept scope immediately.
- Identify the model, split, sample count, preprocessing and aggregation behind each result.
- Keep original baseline results and later candidate results in separate tables.
- Describe negative findings, annotation problems and the failed user upload honestly.
- Do not turn correlation into clinical accuracy, pixel accuracy into foreground segmentation quality, or a passed safeguard into proof of a correct mask.
- Do not claim five-fold cross-validation, three seeds, clinical validation, reliable authentication or a fresh unseen smartphone test dataset.
- Do not claim that preprocessing or attention clearly improved performance in the baseline study.
- Use the latest launcher behaviour in Section 14; several older documents preserve earlier baseline-retention decisions.
- If this Markdown file is supplied alone, it contains the essential narrative and numbers. Its relative links and evidence paths require the repository to inspect the underlying artifacts.

## 2. What the project is about

### 2.1 Identity and scope

**Assigned title:** Deep-Learning-Based Sclera and Iris Segmentation for Ocular Diagnostics and Biometric Validation.

**Team recorded in the project:** Team 37; Haren A. and Pranav Sharma; Computer Vision, seventh-semester B.Tech CSE; Amrita Vishwa Vidyapeetham, Bengaluru.

In plain language, the system takes a colour photograph of one eye and labels each pixel as:

- **Sclera:** the visible white region around the iris.
- **Iris:** the coloured ring around the pupil.
- **Background:** everything else, including skin, eyelids, eyelashes, eyebrows and, according to these annotations, the pupil.

The segmentation supports two downstream demonstrations:

1. Measure colour within the predicted sclera, producing a redness index and LAB colour values.
2. Extract a masked iris crop; offline experiments compare image features from iris crops for same-eye versus different-person matching.

The project is primarily a **semantic segmentation study with downstream feasibility experiments**. It does not diagnose eye disease, classify medical conditions, establish identity securely, or automatically locate eyes in arbitrary full-face photographs. The assigned title describes motivation; the achieved evidence is narrower.

The academic contribution is the integrated implementation, controlled comparisons, evaluation, failure analysis and local demonstration. U-Net, Attention U-Net and ResNet are established architectures, not architectures invented by this team.

### 2.2 Research questions

The original study asks:

1. How well can U-Net variants segment sclera and iris in UBIPr single-eye images?
2. Does glare removal plus CLAHE help?
3. Do attention gates help?
4. How does a larger U-Net with an ImageNet-pretrained ResNet34 encoder compare?
5. Does anatomical post-processing improve validation performance?
6. How well does the selected model transfer to MASD close-up eye images?
7. How much do predicted masks change sclera colour measurements compared with annotated masks?
8. Are generic iris-crop features useful for a modest matching experiment?

The audit adds questions about leakage, provenance, numerical correctness, input handling, trustworthy display of results, sampling uncertainty and deployment limitations. The later training study asks whether wider framing augmentation improves close-up segmentation while preserving native-image performance.

## 3. Data, labels and split design

### 3.1 UBIPr: the main dataset

Local location: `ubipr1/single_eye/`.

| Property | Recorded value |
|---|---:|
| Image/mask pairs | 11,018 |
| Subjects | 261 |
| Training subjects / images | 183 / 7,754 |
| Validation subjects / images | 39 / 1,704 |
| Test subjects / images | 39 / 1,560 |
| Subject split seed | 42 |
| Model resolution | 288 high × 416 wide |

The project describes UBIPr as distance-captured periocular images, approximately 4–8 m. The eye occupies a small part of these images. At the prepared resolution, median sclera occupancy is about 0.8%; iris occupancy is about 1.6% in the project summaries.

Filenames follow `C<subject>_S<session>_I<image-index>_<L/R>`. Splitting by the `C<subject>` identifier keeps a person's images, sessions and both eyes in one split. This prevents the same person's other eye from entering another split.

Raw annotation values were investigated before training and preserved during the audit:

| Raw value | Meaning in this dataset | Training class |
|---|---|---:|
| 0 | Unlabelled/background regions | 0 |
| 85 | Iris | 2 |
| 170 | Sclera | 1 |
| 255 | Eyebrow | 0 |

There is no separate skin label in the supplied masks. The pupil is generally an internal background hole, so it must not be relabelled as iris simply because another dataset uses a different convention. Two separated sclera patches are anatomically normal; the original audit reported them in 61.6% of masks.

`scripts/make_splits.py` creates the subject partitions. **The current script and all eight split/fold files match the preserved pre-audit snapshot.** The file open in the user's IDE, `audit_baseline_20261207/scripts/make_splits.py`, is the backup copy. The active script is `scripts/make_splits.py`; the audit did not redesign the splits.

Five fold files exist, but five-fold training was not performed. Their existence must not become a cross-validation claim.

### 3.2 MASD: external sclera evaluation

Local locations: `MASD/Images/` and `MASD/Masks/`.

The discovery log records 2,606 image files, 2,614 mask files, 2,595 matched pairs, and **2,584 usable pairs** after excluding unsuitable pairs such as size mismatches, non-binary masks and empty masks. Whitespace differences in image/mask names were handled during pairing.

MASD has binary sclera annotations. It cannot provide iris segmentation scores. An unlabelled iris in this binary dataset is not a supervised iris-negative class for three-class training.

MASD was not used for baseline training or original model selection. It was subsequently inspected during the audit, so later MASD experiments are descriptive/exploratory external evaluations, not newly untouched evidence.

Measured median sclera area fraction:

| Dataset | Median fraction of prepared image occupied by sclera |
|---|---:|
| UBIPr | 0.007971 |
| MASD | 0.107914 |

This supports a substantial framing/scale mismatch. It does not isolate camera, lighting or annotation differences as separate causal factors.

### 3.3 Preparation and caches

Images are aspect-padded with replicated edge pixels, then resized to 288 × 416. Masks are padded with background and resized using nearest-neighbour interpolation. This preserves integer class IDs and avoids stretching the eye.

Cached arrays include original resized RGB, enhanced RGB, mapped class masks and glare masks. The large cache, approximately 11 GB, normally lives at `~/cv_pro_cache`, outside the OneDrive project folder. `CVPRO_CACHE` can override that location. The repository keeps split files rather than the large cache.

The original cache has incomplete historical provenance. The audit reconstructed 64 sampled entries per dataset and found exact agreement for all four array types. That verifies those sampled entries, not every historical cached byte or the complete history of the cache.

## 4. Original system and baseline methodology

### 4.1 End-to-end application pipeline

```mermaid
flowchart TD
    A[Colour single-eye photograph] --> B[Validate file and dimensions; apply orientation]
    B --> C[Aspect padding and resize to 288 by 416]
    C --> D[Raw or enhanced RGB according to checkpoint]
    D --> E[ImageNet normalisation]
    E --> F[U-Net family: background, sclera, iris logits]
    F --> G[Softmax and argmax; optional post-processing]
    G --> H[Mask and overlay in display/original coordinates]
    G --> I[Predicted sclera intersect valid image pixels minus glare]
    C --> J[Original resized colours]
    I --> K[Quality/support checks]
    J --> K
    K --> L[SRI and LAB values, or explicit unavailable result]
    G --> M[Map iris mask to original image and extract masked crop]
```

The colour measurement uses **original resized colours**, never CLAHE-enhanced or inpainted RGB. Enhancing colours for segmentation would otherwise change the quantity being measured.

### 4.2 Glare removal and CLAHE

The enhanced configurations use glare detection, Telea inpainting and CLAHE on the LAB lightness channel. The original implementation tightened the brief's proposed glare thresholds after checking training images, because the initial thresholds marked broad bright sclera as glare.

Final recorded settings include:

- Near saturation: grey ≥ 240, or HSV value ≥ 0.97 with saturation ≤ 0.05.
- Local brightness: 7-pixel white top-hat, threshold 60.
- Small blob constraint: at most 0.3% of image area.
- Dilation: 2 pixels; Telea radius: 3.
- CLAHE: clip limit 2.0, tile grid 8 × 8.

The final historical glare check reports about 0.32% of annotated sclera pixels marked. The earlier threshold-development sweep has different before/after numbers because it is a different sample/check; do not merge those denominators.

This preprocessing design already existed before the independent audit. `src/preprocess.py` is unchanged from the preserved snapshot.

### 4.3 Networks and configurations

| Study row | Configuration | Architecture | Input |
|---|---|---|---|
| 1 | `unet_raw` | Scratch U-Net | Original resized RGB |
| 2 | `unet_prep` | Scratch U-Net | Glare removal + CLAHE |
| 3 | `attunet_raw` | Scratch Attention U-Net | Original resized RGB |
| 4 | `attunet_prep` | Scratch Attention U-Net, originally proposed combination | Glare removal + CLAHE |
| 5 | `resunet34_raw` | U-Net with ImageNet-pretrained ResNet34 encoder | Original resized RGB |

The scratch networks have four downsampling stages and widths 16–32–64–128–256. Attention U-Net applies additive attention gates to skip connections. All models output three class logits per pixel.

Parameter counts:

- U-Net: **1,942,611**.
- Attention U-Net: **1,975,983**.
- ResNet34 U-Net: **24,436,659**.

The larger pretrained model differs in both pretraining and capacity. The comparison cannot isolate the effect of pretraining alone.

A `resunet34_prep.yaml` config exists, but the published five-configuration study used `resunet34_raw`. The preprocessing choice for model 5 was made from **U-Net seed-0 validation**: raw 0.7991 versus enhanced 0.7978. This is a proxy decision, not a direct controlled ResNet34 raw-versus-enhanced experiment.

### 4.4 Baseline training

| Setting | Final baseline protocol |
|---|---|
| Runs | Five configurations × seeds 0 and 1 = ten runs |
| Epoch cap | 15 for every run |
| Batch size | 16 |
| Loss | 0.5 × soft Dice + 0.5 × cross-entropy |
| Loss classes | Background, sclera and iris |
| Optimiser | AdamW |
| Learning rate / weight decay | 0.0001 / 0.0001 |
| Scheduler | ReduceLROnPlateau on validation foreground mIoU; factor 0.5, patience 5 |
| Early-stopping patience | 15 |
| Checkpoint criterion | Best validation foreground mIoU |
| Precision on tested GPU | bfloat16 autocast |
| Hardware | RTX 4050 Laptop GPU, approximately 6 GB VRAM |

GPU augmentation includes horizontal flips, rotation ±15°, scale 0.9–1.1, translation ±6%, and colour jitter. Masks follow the geometric transformations with nearest-neighbour sampling. Vertical flips are not used.

The project initially considered longer schedules and three seeds. Runtime constraints led to 30 → 20 → 15 epochs and finally two seeds, documented in `DECISIONS.md`. An earlier 30-epoch U-Net run was archived. The final published ten runs all use the 15-epoch cap.

The early-stopping patience equals the cap, making early stopping effectively inactive. Do not say the models trained to convergence or that early stopping demonstrably shortened these runs.

Before long training, the original project performed model smoke tests and an Attention U-Net overfit check on 16 images, reaching about 0.91 IoU after 300 steps. Historical total baseline training time is about 3.7 hours; laptop clocks and thermal/power conditions varied.

### 4.5 Metrics and post-processing

For a foreground class, IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN), precision = TP/(TP+FP), and recall = TP/(TP+FN).

Scores are computed per image and averaged. Foreground mIoU averages sclera and iris per image, then averages images. A class absent in both annotation and prediction has undefined IoU/Dice and is omitted from that mean; a false-positive class with no annotated pixels has zero overlap. Undefined precision/recall denominators are also excluded. Consequently, an aggregate foreground mean need not exactly equal the average of the two separately aggregated class means when missing-class patterns differ.

The reported two-seed standard deviation uses `ddof=1`. It is not a 95% confidence interval. Pixel accuracy is dominated by background and is not the headline metric.

Post-processing preserves the two possible sclera patches and the iris pupil hole. Validation showed a small mean loss for the selected configuration, approximately −0.000192 mIoU, so the baseline selector sets post-processing **off**. It remains an optional app control.

## 5. Original results to preserve in the final report

### 5.1 Five-configuration test ablation

These are **two-seed means ± sample standard deviations**, on 1,560 UBIPr test images, without post-processing. They are not results for the later fine-tuned candidate.

| Configuration | Sclera IoU | Iris IoU | Foreground mIoU | Foreground mean Dice |
|---|---:|---:|---:|---:|
| U-Net raw | 0.7274 ± 0.0008 | 0.8577 ± 0.0000 | 0.7919 ± 0.0001 | 0.8628 ± 0.0004 |
| U-Net enhanced | 0.7261 ± 0.0003 | 0.8563 ± 0.0027 | 0.7907 ± 0.0011 | 0.8627 ± 0.0006 |
| Attention U-Net raw | 0.7295 ± 0.0004 | 0.8581 ± 0.0024 | 0.7929 ± 0.0011 | 0.8637 ± 0.0011 |
| Attention U-Net enhanced | 0.7284 ± 0.0006 | 0.8563 ± 0.0015 | 0.7914 ± 0.0001 | 0.8628 ± 0.0002 |
| ResNet34 U-Net raw | 0.7376 ± 0.0017 | 0.8643 ± 0.0007 | **0.8002 ± 0.0006** | **0.8688 ± 0.0005** |

Source: `results/ablation.csv` and `results/ablation.md`. The 0.0000 rounded standard deviation is not necessarily exactly zero.

The original selected single checkpoint is `runs/resunet34_raw/seed0/best.pt`. Its test foreground mIoU is approximately **0.800592**, usually rounded to **0.8006**. This differs from the two-seed mean of 0.8002.

Interpretation:

- Attention and preprocessing effects are small and not clearly beneficial in these two seeds.
- The originally proposed enhanced Attention U-Net did not win.
- ResNet34 U-Net performs better in this study, with capacity/pretraining confounding.
- The report's threshold `max(2 × seed spread, 0.002)` is descriptive, not a formal significance test.
- The initial audit's implementation fixes did not improve these segmentation scores; it preserved the same weights and tables.

### 5.2 Original cross-dataset result

| Dataset | Sclera IoU | Sclera Dice | Sclera precision | Sclera recall |
|---|---:|---:|---:|---:|
| UBIPr test, selected baseline seed 0 | 0.7388 | 0.8319 | 0.8262 | 0.8731 |
| MASD, 2,584 usable pairs | **0.1458** | **0.2217** | **0.9083** | **0.1465** |

High MASD precision with very low recall means the model finds limited sclera regions and misses most of the annotated sclera. This is a central generalisation limitation, not a result to hide. No MASD iris score exists.

### 5.3 Original sclera colour experiment

SRI is the **mean of per-pixel R/(R+G+B)** over usable sclera pixels. It is not the ratio of channel means and not a clinical severity score. LAB a* measures a red–green coordinate; b* measures yellow–blue. The implementation converts OpenCV's encoded channels by subtracting 128 for a* and b*.

The historical comparison uses predicted versus annotated masks on the same original resized RGB, excluding glare. There are **1,513 valid paired images out of 1,560** under the original support convention.

| Indicator | Predicted-vs-annotation Pearson r | Mean absolute difference | Mean bias, prediction minus annotation |
|---|---:|---:|---:|
| SRI | 0.939 | 0.0046 | −0.0015 |
| LAB a* | 0.959 | 0.5281 | −0.0635 |
| LAB b* | 0.965 | 0.6201 | −0.0513 |

These quantify agreement between two mask-based measurements, not agreement with a doctor's grade. There are no clinical disease/severity labels in this experiment. Camera white balance and lighting affect the values.

### 5.4 Original iris matching experiment

The offline experiment uses 1,543 images from 39 test subjects with iris support in both mask sources. It extracts generic ImageNet ResNet50 global-average-pooled features, 2,048 dimensions, and compares cosine similarity. The original matching pipeline uses standardised crops; this differs from the later native-resolution app export.

Genuine pairs: same person and same eye, different images. Impostor pairs: different people. Opposite eyes of one person are excluded.

| Mask source | Historical pairing protocol | AUC | EER |
|---|---|---:|---:|
| Annotated iris | All pairs | 0.675 | 36.3% |
| Annotated iris | Cross-session genuine pairs only | 0.660 | 37.5% |
| Predicted iris | All pairs | 0.725 | 33.2% |
| Predicted iris | Cross-session genuine pairs only | 0.716 | 34.0% |

The historical cross-session row restricts genuine pairs but retains all impostor pairs. The audit supplied a consistent protocol in Section 9.3. Generic features, low iris resolution, no rubber-sheet normalisation, and EER around one third make this a weak feasibility result. No authentication threshold or live identity-verification service was deployed.

## 6. Timeline: what existed and what happened afterward

| Stage | Work and outcome |
|---|---|
| 27 November 2026: original build | Environment/GPU setup; dataset and mask discovery; subject splits; preparation/cache; glare tuning; networks/loss/metrics; ten final baseline runs; evaluation; downstream experiments; figures/report; original FastAPI app and tests. |
| 7 December: audit starts | Preserved source/results snapshot; checked the existing baseline; recorded 20 passing baseline tests; inspected source, data, checkpoints, app and claims. |
| 7–8 December: audit corrections and analyses | Fixed implementation defects; added quality/support handling and app comparisons; independently checked results; ran framing, colour, matching, timing and subject-bootstrap analyses; wrote audit/submission materials. No training in this phase. |
| 8 December: presentation verification | Fresh full-check workflow, independent numerical reproduction, browser flows and preservation checks; documented readiness for the bounded research/demo scope. |
| 8 December: actual user-upload failure | Reproduced a misleading colour reading caused by an incorrect segmentation mask; added fragmentation-based suppression; documented the limitation. |
| 8 December: controlled training follow-up | Resumed the frozen four-run robustness experiment; completed matched mixed/native runs, validation, fixed-candidate test evaluation, safeguard audit and saved-photo review. |
| 8 December: launcher change | At the user's request, batch startup switched to the validation-selected close-up candidate with explicit experimental attribution. Direct Python startup retained the original selector. |
| 8 December: this handoff | Reconciled source, snapshot and saved evidence into this document; freshly checked preservation and candidate identity. No training or app changes were performed for this documentation task. |

The records also mention a robustness seed-0 run interrupted after four completed epochs and resumed from its saved training state. Do not describe the continuation as four entirely fresh runs from random initialisation.

## 7. Independent audit: what was checked

### 7.1 Preservation and reproducibility

The audit retained baseline checkpoints, splits and historical result files. New evidence went into dated directories, especially `results/audit_20261207/`. It recorded hashes rather than silently overwriting the original experiment.

The checkpoint audit checked all ten best-checkpoint records against training logs and configuration metadata. All runs had 15 epochs, and stored best validation values agreed with the logs within rounding.

The independent numerical checker recomputed table summaries from per-image files and used separate NumPy overlap calculations/raw-image reconstructions. Later full selected-checkpoint evaluation covered all 1,560 test images. These are different levels of checking; a 60-image raw reconstruction is not the same as a complete raw-data reconstruction of the entire dataset.

### 7.2 Data and leakage

Recorded audit findings:

- All 11,018 UBIPr image/mask pairs decode and have matching dimensions.
- Class values and filename structures agree with the documented mapping.
- Train/validation/test subjects are disjoint, including left/right eyes under the declared subject IDs.
- No cross-split identical file hashes or identical decoded-image hashes were found.
- No cross-split candidates with dHash distance ≤ 2 were found in the implemented screen.
- Sampled caches match reconstruction as described in Section 3.3.

The perceptual screen is not an exhaustive proof against every possible near duplicate. Subject identifiers also cannot establish facts about participant identity beyond the supplied dataset metadata.

### 7.3 Methods and interpretation

The audit confirmed model output shapes, attention placement, input normalisation, finite gradients, loss classes and metric conventions. It also identified interpretive limitations:

- Background is included in loss but excluded from foreground headline metrics.
- Fifteen epochs with patience fifteen does not demonstrate effective early stopping.
- Two seeds provide limited information about training variability.
- Model 5 preprocessing was chosen using a U-Net proxy.
- Pretraining and parameter count differ together.
- App confidence is uncalibrated softmax confidence.
- Some worst examples contain missing/misplaced annotations; those observations do not prove that every low score is an annotation error.

## 8. Corrections and application updates

### 8.1 Bind sample ground truth to the actual uploaded file

**Before:** An unrelated upload with compatible dimensions could be associated with a selected sample's annotation, producing meaningless per-image scores.

**Change:** When a sample ID is supplied, `app/server.py` now requires exact equality between uploaded bytes and that sample's stored image bytes. A mismatch is rejected with `sample_mismatch`. Arbitrary uploads do not receive invented ground-truth overlap scores.

**Verification:** Regression with a different photograph of the same size, plus sample/upload API and browser flows.

### 8.2 Correct orientation and limit decoded uploads

**Before:** EXIF orientation was ignored and there was no decoded-image dimension cap.

**Change:** Inspect headers before decoding, enforce bounded reads, validate the image with a fresh reader, and apply EXIF transforms before geometry checks. Limits are **10 × 1024 × 1024 bytes**, **16,000,000 pixels**, and **8,192 pixels per side**. Supported formats are JPEG, PNG, BMP and WebP.

Existing simple checks also reject unusable cases such as grayscale, tiny, nearly uniform or strongly portrait-shaped inputs. Those checks are not an eye detector.

**Issue encountered and fixed:** Reading PNG EXIF metadata could consume/close the reader before `verify()`. Verification was changed to use a fresh reader.

### 8.3 Exclude padding and require meaningful colour support

**Before:** Aspect padding could enter measurements and any nonzero sclera support was enough for a reading.

**Change:** The app computes a valid-image region, excludes padding and glare, and requires **100 usable sclera pixels at model resolution**. Unsupported outputs become explicit unavailable readings with reasons. Area fractions and confidence displays also use valid image pixels.

`src/downstream.redness()` gained optional validity and minimum-support arguments. Its default remains compatible with the old offline computation; the app explicitly supplies the stricter support floor. This is why preserving historical tables and improving app handling are compatible.

**Interpretation:** This reduces unsupported display behaviour. It does not prove improved colour accuracy on the same valid images; Section 9.2 shows unchanged SRI values on the common cohort.

### 8.4 Add explicit quality information

New `src/quality.py` reports blur, exposure fractions, predicted eye area, model confidence, glare coverage, usable sclera support and substantial iris components.

Current engineering rules include:

| Condition | Behaviour |
|---|---|
| Laplacian variance < 8 | Blur/detail warning |
| More than 80% of valid pixels very dark or very bright | Withhold colour |
| Predicted eye area < 0.2% of valid image | Withhold colour |
| Predicted eye area > 35% | Framing warning |
| Mean predicted-eye confidence < 0.6 | Withhold colour |
| Glare covers more than half of predicted sclera | Withhold colour |
| Fewer than 100 usable sclera pixels | Withhold colour |
| At least two substantial raw iris components | Withhold colour; added after the user-image failure |

For fragmentation, substantial means a component area greater than one quarter of the largest iris component. The check uses the raw prediction so optional cleanup cannot conceal fragmentation.

These thresholds are engineering safeguards, not calibrated correctness probabilities or clinical criteria. A single connected iris can still be incorrectly segmented; Sections 11–13 document this limitation.

### 8.5 Make model input and displayed metrics truthful

For a raw checkpoint, the enhanced-image view is labelled as a preview rather than the actual model input. The app exposes checkpoint-dependent preprocessing metadata.

Later, `/api/model-info` gained `baseline_results_match_active_checkpoint`, and the interface added notices distinguishing active weights from published baseline-study tables. The flag is based on the active checkpoint path relative to the published selector; do not describe it as a content-hash attestation. Separate artifact checks verified the selected candidate's hash.

### 8.6 Add useful comparison and inspection views

The audit extended the existing frontend with:

- IoU and Dice for correctly bound annotated samples.
- Annotation/prediction disagreement overlays; these show disagreement, not automatically verified annotation mistakes.
- The region actually eligible for colour measurement.
- Comparisons using the five existing seed-0 baseline checkpoints, loaded one at a time.
- Clear suppression reasons and checkpoint attribution.
- Image/JSON downloads and more complete responsive/browser checks.

The comparison form field is `comparison_config`. An initial `model_config` name conflicted with Pydantic configuration handling and was corrected.

### 8.7 Preserve native iris crop resolution

Small exported iris crops were previously upscaled despite full-resolution wording. App exports now use the original-image pixels at the native bounding-box crop resolution, with non-iris/pupil/background pixels masked and crop dimensions exposed.

This preserves source pixel resolution; it does not create a higher-resolution segmentation boundary. The mask still originates from 288 × 416 inference and is mapped back to the image.

### 8.8 Fix asynchronous data prefetching

`src/data.py` was corrected to:

- Use the intended CUDA device for the producer stream.
- Register GPU tensors on the consumer stream with `record_stream`.
- Keep pinned host tensors associated with queued transfers.
- Propagate worker exceptions instead of leaving the consumer waiting indefinitely.
- Make queue puts cancellable and stop/join the worker when iteration closes early.
- Synchronise cleanup appropriately.

These address tensor lifetime and hanging-iteration risks. They do not retrospectively change the preserved trained weights. CPU/GPU early-close and worker-error tests were added.

### 8.9 Fix fp16 training fallback

`scripts/train.py` now uses a CUDA `GradScaler` when dtype is float16, checks for non-finite loss, and saves/restores scaler state with checkpoints. The historical runs used bfloat16, so this is a future-training reliability correction, not a reason to claim the old experiment was retrained or numerically improved.

### 8.10 Add future cache provenance

New `src/cache_manifest.py` records preprocessing signatures, source/cache file size and modification-time stamps, and hashes for stem ordering and preprocessing code/configuration. `scripts/prepare_data.py` writes manifests; cache loading validates them.

Stale new manifests are rejected. Legacy caches warn and remain usable after the documented checks. File stamps are not full content hashes of every array/source, and the manifest does not retroactively establish the history of an old cache.

### 8.11 Correct verification and dependency documentation

- Fixed a NumPy boolean identity comparison in `scripts/verify_numbers.py` that could miss out-of-range metrics; it now checks boolean value.
- Added output-directory/file arguments so verification can save new evidence separately.
- Pinned the installed package versions and added `requirements-tested.txt`.
- Documented the active headless OpenCV build and duplicate historical package metadata.
- Updated report/audit generators, README, decisions, progress, improvement plan, viva guidance and demo checklist.

Pinning recorded the working installation; it did not validate a fresh isolated installation or upgrade the environment.

## 9. Additional experiments performed during the initial audit

### 9.1 Fixed framing intervention, without training

A fixed half-scale transformation shrank image content, padded with replicated borders, inferred probabilities and mapped them back. A second variant averaged native and half-scale probabilities.

| Dataset | Variant | Images | Sclera IoU | Iris IoU |
|---|---|---:|---:|---:|
| MASD | Baseline | 2,584 | 0.1458 | Not annotated |
| MASD | Half-scale | 2,584 | 0.3794 | Not annotated |
| MASD | Two-scale average | 2,584 | 0.1873 | Not annotated |
| UBIPr validation sample | Baseline | 256 | 0.7533 | 0.8927 |
| UBIPr validation sample | Half-scale | 256 | 0.3082 | 0.7775 |
| UBIPr validation sample | Two-scale average | 256 | 0.5800 | 0.8792 |

The MASD improvement supports the framing hypothesis, but the severe UBIPr validation loss prevented deployment. Neither inference transformation is the later trained candidate. Sources: `results/audit_20261207/framing_summary.csv`, `framing_per_image.csv` and `framing_examples.png`.

### 9.2 Colour support, bias and contamination analysis

With padding/glare exclusion and the 100-pixel support rule, **1,508 of 1,560** test images have paired readings; **52 are excluded**.

| SRI statistic on that paired cohort | Value |
|---|---:|
| Pearson correlation | 0.941331 |
| Mean absolute error | 0.004437 |
| Bias, prediction minus annotation | −0.001438 |
| Descriptive agreement limits | −0.023819 to 0.020944 |

On exactly those same 1,508 images, baseline and corrected SRI values/summary metrics are identical. The improvement over the old full-cohort correlation is a selection effect from exclusions, not demonstrated measurement improvement.

A median-based exploratory control has MAE 0.003380 and correlation 0.934113. It was not promoted as a validated replacement. The scientific comparison uses the stated support rule, not every app exposure/confidence safeguard. Sources: `colour_summary.json`, `colour_paired_comparison.json`, `colour_measurements.csv` and `colour_analysis.png` in the audit directory.

### 9.3 Consistent-session iris matching controls

The audit required **both genuine and impostor pairs** to cross sessions and added an unmasked predicted-bounding-box control.

All rows below use 1,543 images, 39 subjects, 5,760 genuine pairs and 435,852 impostor pairs.

| Feature crop source | AUC | EER |
|---|---:|---:|
| Annotated mask | 0.6669 | 0.3682 |
| Predicted mask | 0.7166 | 0.3389 |
| Unmasked predicted bounding box | 0.6788 | 0.3694 |

EER 0.3389 means approximately **33.89%**, not 0.3389%. The predicted-mask crop remains weak; the unmasked-box control does not explain its apparent advantage over annotated-mask crops. Annotation quality, crop geometry, alignment and generic-feature sensitivity remain possible factors. The hundreds of thousands of pairs are not independent participant samples.

Source: `results/audit_20261207/matching_controls.json`. The control uses existing local ResNet50 weights and refuses to download missing weights.

### 9.4 Comparable model-forward benchmark

Protocol: batch 1, 288 × 416, three warm-up forwards, ten timed forwards, CUDA synchronisation, bfloat16 GPU and float32 CPU with four threads. Preprocessing and encoding are excluded.

| Configuration | GPU median ms | CPU median ms |
|---|---:|---:|
| U-Net raw | 6.9470 | 62.0762 |
| U-Net enhanced | 4.0235 | 61.5261 |
| Attention U-Net raw | 6.4001 | 78.2166 |
| Attention U-Net enhanced | 6.9090 | 69.2896 |
| ResNet34 U-Net raw | 9.4042 | 156.8357 |

These are short sequential laptop measurements with potential thermal/order effects, not proof that enhanced-input models are faster. There was no equivalent historical batch-1 benchmark, so no audit speedup claim is justified. Source: `results/audit_20261207/inference_benchmark.csv`.

### 9.5 Subject-level uncertainty

The audit averaged the two trained seeds per image, formed equal-weight subject means, and ran 2,000 subject-bootstrap draws over 39 test subjects.

The paired ResNet34-minus-raw-U-Net subject-macro mIoU difference is **0.008314**, with a percentile 95% interval **[0.006349, 0.010351]**.

This is conditional on the trained checkpoints and measures subject-sampling uncertainty. It is not an interval over future random training seeds and is not the original image-weighted headline score. Source: `results/audit_20261207/subject_uncertainty.json`.

## 10. Presentation verification and failures found during auditing

The saved fresh baseline verification in `results/final_validation_20261208/` reports:

| Check | Recorded result |
|---|---|
| Full unit/API/regression suite at that stage | 38 passed |
| Subject separation | 183/39/39 subjects; no overlap |
| Full selected-checkpoint test reproduction | 1,560 images; mIoU 0.8006; maximum checked aggregate difference 0.0000094 |
| Independent numerical checker | Passed; includes 60 raw-image reconstructions and saved-table/downstream checks |
| Raw reconstruction detail | Mean absolute IoU difference 0.0005; maximum 0.0056, within that checker's tolerance |
| Clean server process | Ready in 29.6 seconds in that run |
| Real-image smoke requests | 6/6 succeeded |
| Browser workflow | 45 screenshots; desktop/laptop/phone; light/dark; zero console/page errors |
| Download/input checks | Four verified downloads; synthetic drop and paste events passed |
| Browser network check | Non-local browser requests blocked; none observed |
| Preservation/deliverables | Ten checkpoint hashes unchanged; baseline result bytes unchanged; seven report figures present |

Previous full audit checks recorded 37 tests and slightly different timing/reproduction differences. These are different executions, not contradictory measurements. The original baseline had 20 tests; later additions increased coverage.

Recorded problems were fixed or explicitly bounded:

- PNG reader/EXIF verification issue: fixed with a fresh reader.
- Pydantic `model_config` form-name conflict: fixed by renaming the field.
- A later pytest fixture/cache permission issue: rerun with a fresh workspace temporary directory and cache plugin disabled; no test was removed to obtain success.
- Screenshot instability from scrolling/animation: capture workflow stabilised.
- Initial launcher Python detection using `where python`: replaced with `python --version` because Python worked despite the former reporting absence.
- Temporary launcher test cleanup timeout: stopped the verified test processes and checked that the temporary port closed.

These checks establish the tested behaviours. They do not establish arbitrary-upload accuracy. Browser network blocking is not OS-wide offline isolation; synthetic browser events are not native operating-system clipboard/drag tests. Chromium was exercised, not every browser.

The historical decision to present the project was explicitly limited to an undergraduate segmentation study and proof-of-concept outputs. The later user-image failure qualified that decision rather than being hidden.

## 11. Actual close-up upload failure and immediate correction

A user-supplied **554 × 554** eye photograph exposed a concrete failure after the baseline checks:

- The predicted sclera lay partly inside the grey iris.
- Visible red sclera near the sides was largely missed.
- The app returned SRI **0.342310**, LAB a* **1.150844**, from **948** model-resolution pixels.
- It reported the reading as valid; glare exclusion removed none of those measured pixels.

The root cause was the wrong segmentation/measurement region. It was not evidence that the visible sclera had little redness and was not corrected by simply increasing the displayed value.

The app already noticed multiple substantial iris components but only warned. The correction made this condition suppress colour, and inspected raw predictions so optional post-processing could not hide fragmentation. Wording was changed to allow fragmented segmentation rather than assert that the image contained multiple actual eyes. The gauge description was clarified to describe measured-pixel comparisons, not whole-eye severity.

After the fix, the recorded complete suite had **39 passing tests**. The exact failing upload produced unavailable colour with a fragmentation reason; a normal sample still produced a reading; targeted browser checks had zero errors. Evidence: `results/red_eye_review_20261208/`.

This corrected the application's handling of that detected failure pattern. It did not repair the underlying predicted mask or prove other bad masks would be rejected.

### Whole-dataset audit of the safeguard

The subsequent audit applied the existing safeguards without tuning them:

| Dataset | Images | Baseline readings accepted | Accepted with sclera IoU < 0.5 |
|---|---:|---:|---:|
| UBIPr validation | 1,704 | 1,694 | 120 |
| MASD | 2,584 | 1,278 | 1,244 |

Thus **97.34% of accepted MASD readings** had sclera IoU below 0.5. That is direct evidence that `valid=true` is not a segmentation-correctness certificate. IoU 0.5 is a descriptive evaluation bin using annotations, not a clinical label or an inference-time ground-truth threshold.

Source: `results/quality_gate_audit_20261208/summary.json`, protocol and per-image CSVs.

## 12. Controlled close-up robustness training

### 12.1 Why another experiment was needed

The initial fixed-scale inference trick helped MASD but damaged native validation. The uploaded failure further showed that the baseline's framing tolerance was limited. The follow-up therefore trained wider framing tolerance under a fixed protocol, with controls to distinguish augmentation effects from simply training longer.

This is the stage that actually adds training. The earlier audit did not.

### 12.2 Frozen protocol

Sources: `configs/robustness_20261208.json`, `runs/robustness_20261208/protocol.json`, and `src/framing.py`.

| Setting | Value |
|---|---|
| Starting architecture | Existing raw-input ResNet34 U-Net |
| Initialisation | Each seed's own original baseline checkpoint |
| Seeds | 0 and 1 |
| Training modes | Mixed native/cropped and matched native-only control |
| Runs | Four |
| Additional epochs | Eight per run |
| Batch size | 8 |
| AdamW learning rate | 0.00003 |
| Weight decay | 0.0001 |
| Configured total budget | Three hours |
| Recorded sum of epoch times | About 1.33 hours; excludes startup/initial validation |

The mixed mode uses 50% native views and 50% crops drawn from the original-resolution training images. Crops use annotated eye bounds, context sampled log-uniformly from 1.2–5.0, aspect sampled uniformly from 1.0–1.8, and centre jitter ±4%. Images and labels transform together. Native controls use the same optimisation and GPU augmentation without the added mixed framing distribution.

Annotations locate training crops and labelled validation/test stress views. **Deployment inference has no annotation-driven crop oracle.** No user photo, MASD image or UBIPr test image enters training or checkpoint selection.

### 12.3 Validation and selection

During training, native validation and fixed subject-balanced close/medium panels guide checkpointing. Stress panels use up to six images per subject per view. Close views use context 1.4/aspect 1.25; medium views use context 2.5/aspect 1.5.

Weighted checkpoint score:

`0.50 × native mIoU + 0.25 × close mIoU + 0.25 × medium mIoU`, with the native-score floor prioritised.

Before final qualification, all validation images are evaluated in all three views. Frozen requirements are:

1. Native mIoU drop no greater than 0.005 against the matched baseline.
2. Average close/medium mIoU gain at least 0.05.
3. Stress performance improvement over matched native-only controls.
4. Requirements met in both mixed-crop seeds.

Preflight checks reject changed frozen splits/baseline hashes and incomplete or inconsistent controls. The orchestration runs full validation first, and permits candidate holdout/quality/photo review only after validation qualification. Candidate identity is locked by a saved hash.

This is a locally frozen protocol, not a claim of public preregistration. Already-inspected test/MASD datasets do not become newly independent by being placed in a folder named `holdout`.

### 12.4 Completed runs and full validation results

All four runs completed eight additional epochs. Selected epochs below are displayed as human-readable epoch numbers; some stored baseline checkpoint metadata uses zero-based indexing.

| Run | Native mIoU | Close mIoU | Medium mIoU | Selected epoch |
|---|---:|---:|---:|---:|
| Baseline seed 0 | 0.8074 | 0.0727 | 0.7195 | 9 of original training |
| Mixed seed 0 | 0.8075 | 0.8198 | 0.8083 | 7 of fine-tuning |
| Native control seed 0 | 0.8074 | 0.0991 | 0.7285 | 1 of fine-tuning |
| Baseline seed 1 | 0.8069 | 0.0659 | 0.7119 | 8 of original training |
| Mixed seed 1 | 0.8073 | 0.8096 | 0.8086 | 8 of fine-tuning |
| Native control seed 1 | 0.8078 | 0.1649 | 0.7426 | 6 of fine-tuning |

| Mixed seed | Native mIoU change | Average stress gain | Stress gain over native control | Qualified |
|---|---:|---:|---:|---|
| 0 | +0.000145 | +0.417928 | +0.400185 | Yes |
| 1 | +0.000387 | +0.420221 | +0.355378 | Yes |

**Selected candidate:** `runs/robustness_20261208/mixed/seed0/best.pt`.

**SHA-256:** `90a9cf325354d0293a64c407eacf2186649361f9e49eb58ed2eceb368adcca95`.

Source: `results/robustness_20261208/validation/selection.json` and `summary.json`.

### 12.5 Fixed-candidate UBIPr test results

Each view covers the 1,560 test images. Close/medium views are synthetic, annotation-guided stress views of those same images, not additional independent photographs.

| Selected seed-0 run | Native test mIoU | Close test mIoU | Medium test mIoU |
|---|---:|---:|---:|
| Original baseline | 0.8006 | 0.0637 | 0.6975 |
| Mixed-crop candidate | **0.8014** | **0.8180** | **0.8014** |
| Matched native-only control | 0.7985 | 0.0927 | 0.7081 |

The large close-up improvement, combined with the control results, supports a framing-robustness benefit. Native performance is approximately maintained. It does not establish a large native-dataset gain or reliable real-camera colour measurement.

Source: `results/robustness_20261208/holdout/summary.json` and per-image CSVs.

## 13. Candidate external evaluation and saved-photo review

### 13.1 Candidate quality audit

| Dataset | Images | Candidate sclera IoU, all images | Readings accepted | Accepted with sclera IoU < 0.5 |
|---|---:|---:|---:|---:|
| UBIPr validation | 1,704 | 0.7450 | 1,696 | 119 |
| MASD | 2,584 | 0.4910 | 2,569 | 1,103 |

MASD sclera IoU improves from 0.1458 to 0.4910. However, **42.93% of accepted candidate MASD readings** still have sclera IoU below 0.5. Greater acceptance is not automatically better reliability.

Source: `results/robustness_20261208/candidate_quality/summary.json`. The UBIPr row is validation sclera IoU, not test foreground mIoU; do not mix it with the 0.8014 test result.

### 13.2 Review of the saved failure preview

The later review used `results/red_eye_review_20261208/original.png`, a saved app display preview. It may differ from the exact original upload through re-encoding. Its saved SHA-256 is `f0f5fd5400ab3b728af3da01a5b3710bbd98bdeee0b746d46615257191caf369`.

There is no ground-truth mask or clinical grade for this photo. This is a qualitative review performed after validation selection.

| Model in controlled saved-preview review | Colour available | SRI | Sclera pixels used |
|---|---|---:|---:|
| Original baseline with current safeguard | No | Unavailable | 969 |
| Selected mixed-crop candidate | Yes | 0.421126 | 1,340 |

Saved visual-review observations:

- Baseline places sclera inside the visible iris and predicts disconnected iris regions; colour is withheld.
- Candidate follows the iris more plausibly, including a pupil opening.
- Candidate sclera patches lie beside the iris rather than inside it.
- Large visible red sclera regions toward both corners are still labelled background.
- The candidate's measurement therefore covers only part of the visible sclera.

The larger SRI is not proof that the mask or whole-eye redness measurement is correct. The experiment is complete as evidence of improved framing, with residual failures documented.

Sources: `results/robustness_20261208/closeup_review/summary.json`, `visual_review.json`, and each model's response/mask/overlay files.

**Keep separate evidence records separate:** the later launcher smoke-test JSON records a preview upload with SRI 0.355160 and 415 used pixels. That is not the controlled-review value above. Its summary does not establish identical input bytes and request settings, so this handoff does not infer the cause of the difference. Use the controlled review for its explicitly identified comparison and the launcher record for startup/UI verification; do not present all photo outputs as interchangeable repeated measurements.

## 14. Current application behaviour and launcher update

The initial follow-up decision retained the baseline selector because the candidate did not resolve arbitrary-upload measurement. **The user then explicitly requested the updated version on every batch launch.** The launcher was changed accordingly.

| Startup method | Checkpoint behaviour now |
|---|---|
| `run_app.bat` | Sets a launcher-local `CVPRO_CKPT` to the selected experimental mixed-crop seed-0 candidate |
| `python app/server.py` | Uses `results/best_model.json` and original baseline if no override is set |
| Direct Python startup with `CVPRO_CKPT` | Loads that override |
| Existing running process | Keeps its already-loaded checkpoint until restarted |

`run_app.bat` uses `setlocal`, changes to its own directory, checks that the candidate exists, verifies Python with `python --version`, prints the experimental-model notice, and passes command-line arguments to the server. The app prints the loaded checkpoint path and displays an experimental notice near upload controls. Results-page tables remain labelled as baseline-study results.

The launcher was tested from the parent directory with an intentionally invalid inherited checkpoint variable. It correctly chose the intended candidate. Recorded checks include:

- Candidate hash matches the validation selection.
- `baseline_results_match_active_checkpoint` is false as expected.
- Experimental notice visible.
- Preview upload succeeds.
- Desktop/phone layout has no horizontal overflow.
- Zero browser errors.
- Candidate API suite: **16 passed in 40.88 seconds**.
- JavaScript syntax check passed.
- Temporary test server stopped.

Source: `results/robustness_20261208/launcher_verification/verification.json` and accompanying evidence.

The app uses FastAPI with hand-written HTML/CSS/JavaScript and local assets, not Streamlit. Main pages are Segment, Model & results, and About. Matching results are an offline experiment displayed through results; this is not a live biometric verification app.

## 15. File-by-file change inventory

This inventory compares current source/configuration/documentation with `audit_baseline_20261207/`. “Added” means absent from that snapshot; it is not a commit-level authorship claim. Dated output directories are covered in Section 16 rather than listing every screenshot, per-image table or temporary pytest fixture.

### 15.1 Core modules and training preparation

| File | Snapshot status | Purpose/change |
|---|---|---|
| `src/cache_manifest.py` | Added | Future cache provenance writing/validation; legacy warnings |
| `src/quality.py` | Added | Measurement support, exposure/confidence/framing checks; later fragmentation suppression |
| `src/framing.py` | Added | Original-resolution mixed framing data and deterministic labelled stress panels |
| `src/data.py` | Modified | Cache validation and safe/cancellable prefetch handling |
| `src/downstream.py` | Modified | Optional valid-region and minimum-pixel arguments for colour measurement |
| `scripts/prepare_data.py` | Modified | Write raw/enhanced cache manifests |
| `scripts/train.py` | Modified | fp16 scaling, finite-loss check, scaler resume state |
| `src/models.py` | Unchanged | Original three model families retained |
| `src/preprocess.py` | Unchanged | Original mapping, geometry and enhancement retained |
| `src/losses.py` | Unchanged | Original Dice/CE implementation retained |
| `src/metrics.py` | Unchanged | Original metric conventions retained |
| `src/postprocess.py` | Unchanged | Original anatomical cleanup retained |
| `src/utils.py`, `src/__init__.py` | Unchanged | Existing utility/module setup retained |

### 15.2 Audit, evaluation and reporting scripts

| File | Snapshot status | Purpose/change |
|---|---|---|
| `scripts/audit_dataset.py` | Added | Dataset, duplicate, cache and checkpoint evidence |
| `scripts/audit_experiments.py` | Added | Framing, colour, matching and timing controls |
| `scripts/audit_statistics.py` | Added | Subject-bootstrap analysis |
| `scripts/audit_browser.py` | Added | Isolated browser verification workflow |
| `scripts/audit_quality_gate.py` | Added | Whole-dataset safeguard audit, including chosen checkpoint |
| `scripts/audit_quality.py` | Added | Fixed validation quality/perturbation screen utility; do not claim outputs absent from the evidence directory |
| `scripts/audit_submission.py` | Added | Additional submission-audit utility; canonical saved findings here use the executed outputs cited above |
| `scripts/make_audit_documents.py` | Added | Generate audit/comparison/verification materials from evidence; corrected browser-coverage reporting |
| `scripts/verify_numbers.py` | Modified | Fix NumPy boolean check; selectable output file |
| `scripts/final_check.py` | Modified | Separate output directory and saved browser logs |
| `scripts/make_report.py` | Modified | More accurate scope/interpretation and audit addendum |
| `scripts/train_robustness.py` | Added | Matched bounded fine-tuning with resumable state |
| `scripts/evaluate_robustness.py` | Added | Frozen-artifact preflight, validation selection, fixed-candidate test evaluation |
| `scripts/complete_robustness.py` | Added | Validation-first completion orchestration and failure/status handling |
| `scripts/review_robustness_closeup.py` | Added | Hash-checked baseline/candidate saved-preview review |
| `scripts/summarize_robustness.py` | Added | Generate evidence-based follow-up report, including visual review and launcher update |
| `scripts/check_model_identity_ui.py` | Added | Check baseline versus override attribution in browser layouts |

The original scripts `audit_data.py`, `downstream.py`, `evaluate.py`, `figures.py`, `glare_debug.py`, `gpu_check.py`, `make_splits.py`, `progress.py`, `run_queue.py`, `split_stats.py`, and `summarize_results.py` remain unchanged from the snapshot. An unchanged script may import a changed shared module; byte equality does not mean the entire runtime dependency graph is unchanged.

### 15.3 Application and launcher

| File | Snapshot status | Purpose/change |
|---|---|---|
| `app/server.py` | Modified | Upload safety/orientation, sample binding, valid regions, quality, native crops, Dice/error views, checkpoint comparison/identity |
| `app/static/index.html` | Modified | Additional controls/views, corrected descriptions, experimental-model and provenance notices |
| `app/static/js/app.js` | Modified | Render new outputs, comparisons, suppression reasons and correct model attribution |
| `app/static/css/styles.css` | Modified | Styling/layout for updated views and controls |
| `app/static/icons/mark.svg` | Unchanged | Existing icon retained |
| `run_app.bat` | Modified | Candidate override, missing-checkpoint handling, Python detection, experimental messaging |

### 15.4 Tests and configuration

| File | Snapshot status | Coverage/purpose |
|---|---|---|
| `tests/test_api.py` | Modified | Orientation/dimensions, sample binding, comparison, CPU pipeline, suppression, active-model attribution |
| `tests/test_audit_regressions.py` | Added | Padding/glare support, label mapping, crop masking, prefetch/error cleanup, cache mutation, gradients/scaler |
| `tests/test_framing.py` | Added | Crop-label alignment, empty labels, repeatable subject-balanced panels |
| `tests/test_robustness_selection.py` | Added | Both seeds/controls required; minimum gains; altered frozen artifacts and incomplete controls rejected |
| `tests/test_robustness_completion.py` | Added | Eligible/ineligible follow-up sequence and failure preservation |
| `tests/ui_screenshots.py` | Modified | Expanded responsive views, comparison, gestures, downloads and browser network checks |
| `tests/test_core.py` | Unchanged | Existing metric, loss, split, augmentation/model and post-processing tests retained |
| `configs/robustness_20261208.json` | Added | Separate frozen fine-tuning protocol |
| All six original YAML configs | Unchanged | Original experiment definitions retained |
| All eight `data/splits/*.txt` files | Unchanged | Train/validation/test and fold membership preserved |

### 15.5 Documentation and environment

Modified: `README.md`, `REPORT.md`, `DECISIONS.md`, `PROGRESS.md`, `requirements.txt`, `.gitignore`.

Added since the snapshot: `PROJECT_AUDIT.md`, `BASELINE_COMPARISON.md`, `FINAL_VERIFICATION.md`, `IMPROVEMENT_PLAN.md`, `VIVA_PREPARATION.md`, `DEMO_CHECKLIST.md`, `requirements-tested.txt`.

This handoff adds `CLAUDE_HANDOFF.md`. It does not modify the implementation, datasets, experiment results or launch settings.

## 16. Evidence map for report writing

| Evidence location | What Claude should use it for |
|---|---|
| `audit_baseline_20261207/` | Before-audit source/result snapshot and original documentation |
| `PROGRESS.md` | Stage-by-stage execution history, including interruptions and later decisions |
| `DECISIONS.md` | Reasons for label handling, resolution, budget cuts, model choices and follow-up protocol |
| `REPORT.md` | Original formal report and initial audit addendum; does not by itself tell the full later follow-up story |
| `results/ablation.csv`, `ablation.md` | Original two-seed segmentation results |
| `results/best_model.json` | Original baseline selector and post-processing decision |
| `runs/<baseline-config>/seed*/` | Original weights, logs, completion metadata and per-image results |
| `results/redness*`, `matching*`, `masd*` | Historical downstream and cross-dataset evidence |
| `results/audit_20261207/` | Dataset, numerical, framing, colour, matching, timing, bootstrap and browser evidence |
| `results/final_validation_20261208/` | Fresh baseline presentation verification, preservation and artifact checks |
| `results/red_eye_review_20261208/` | Actual failed-photo response, corrected suppression evidence and saved preview |
| `results/quality_gate_audit_20261208/` | Baseline safeguard audit on all validation/MASD images |
| `runs/robustness_20261208/` | Frozen protocol, four fine-tuning runs, history, resume/completion logs |
| `results/robustness_20261208/validation/` | Complete validation evidence and locked candidate selection |
| `results/robustness_20261208/holdout/` | Fixed-candidate test comparison |
| `results/robustness_20261208/candidate_quality/` | Candidate safeguard audit |
| `results/robustness_20261208/closeup_review/` | Saved-photo masks/overlays, metrics, hashes and visual observations |
| `results/robustness_20261208/model_identity_ui/` | Browser attribution tests; override metadata was mocked for the presentation test |
| `results/robustness_20261208/launcher_verification/` | Actual batch startup with candidate and UI/API checks |
| `results/robustness_20261208/final_tests.txt` | Recorded 53-test complete-suite result |
| `results/robustness_20261208/final_evidence_check.json` | Preservation checks and 27 per-image-table consistency checks |
| `results/robustness_20261208/report.md` | Consolidated follow-up findings and later launcher decision |

Useful figures for the report:

- `figures/audit_overlays.png`: original label interpretation.
- `figures/glare_debug.png`: glare examples.
- `figures/ablation_bars.png`, `training_curves.png`: original comparison/training.
- `figures/qualitative_grid.png`, `failures.png`: segmentation examples and failures.
- `figures/redness_scatter.png`, `iris_crops.png`, `matching_roc.png`: downstream experiments.
- `results/audit_20261207/framing_examples.png`, `colour_analysis.png`: audit analyses.
- Dated browser screenshots and close-up review masks/overlays: application and follow-up evidence.

Use captions that name the checkpoint, split/view and whether a result is baseline or experimental. The saved private user image should only be included in a shared report with the user's permission; the report can describe the failure without reproducing the photo.

The repository also contains `MASTER_PROMPT_cv_pro.pdf` and `Project_Brief_Team_37_CORRECTED_LaTeX.pdf`. Earlier verification records say these were re-read and confirm the proof-of-concept downstream scope and FastAPI requirement. Their text was not freshly extracted for this handoff, so this document does not invent additional assignment requirements or an exact university report template.

## 17. Verification history and checks performed for this handoff

### 17.1 Saved test history

| Stage | Saved result | Meaning |
|---|---|---|
| Original project | 20 tests passed | Original baseline coverage |
| Completed initial audit | 37 tests passed | Expanded regression/API coverage at that point |
| Fresh presentation verification | 38 tests passed | Later complete baseline suite |
| User-image safeguard fix | 39 tests passed | Added fragmentation regression |
| Resumed robustness work | 44 tests passed | Includes framing coverage |
| Completed robustness follow-up | **53 tests passed in 48.12 s** | Complete suite recorded before later launcher changes |
| Subsequent candidate launcher update | **16 API tests passed in 40.88 s**, plus JS/browser checks | Targeted verification of the final launcher/app changes |

Do not add these counts together. They describe successive test suites and different runs. Do not describe the 53-test result as a fresh all-tests rerun after every later change; the saved launcher stage has its own targeted verification.

The completed follow-up also checked **27 full per-image tables**: eighteen validation tables (six runs × three views, 1,704 images each) and nine test tables (three fixed runs × three views, 1,560 images each). Membership and summary means agreed with the saved reports.

### 17.2 Fresh read-only checks for this handoff

While preparing this document, the current workspace was compared directly with the preserved snapshot/evidence:

- **32 original files under the baseline snapshot's `results/` are still present and byte-identical**; no changed or missing files in that comparison.
- **All ten original best-checkpoint SHA-256 values match** `results/audit_20261207/dataset_audit.json`.
- **All eight split/fold files match** the snapshot.
- The selected candidate's current SHA-256 matches the locked validation selection.
- Current source/configuration/document changes were inventoried against the snapshot.
- The batch file and server startup logic were read to establish current checkpoint defaults.

These are fresh preservation/source checks, not a new training, inference, full dataset scan, browser run or complete pytest execution. Historical test outcomes above are quoted from saved evidence.

## 18. Known inconsistencies and how to reconcile them

The repository retains historical records, so Claude must apply chronology rather than copy every sentence as a simultaneous current fact.

| Potential confusion | Correct interpretation |
|---|---|
| “No retraining” in the initial audit | True for that phase; the later robustness stage did four fine-tuning runs |
| “Baseline retained” / `complete_baseline_retained` | Records experiment completion/default selector retention; later batch launcher explicitly activates the candidate |
| “Baseline remains deployed” in an improvement-plan row | Older wording; current batch/direct-Python distinction in Section 14 takes precedence |
| `results/best_model.json` still names original seed 0 | Intentional preservation; batch startup selects the candidate through an environment override |
| Main `REPORT.md` suggests framing training as future work | Its main narrative predates the completed follow-up; include Section 12 as completed work |
| README test row says “12 core + 8 API” | Historical count; use the dated test evidence in Section 17 |
| mIoU 0.8002 versus 0.8006 versus 0.8014 | Baseline two-seed mean versus original selected seed 0 versus fine-tuned candidate native test |
| SRI correlation 0.939 versus 0.941331 | Original valid cohort versus stricter paired cohort; not demonstrated same-cohort improvement |
| Original photo 948 pixels versus saved-preview baseline 969 pixels | Different evidence stages; preview may be re-encoded |
| Candidate controlled-review SRI 0.421126 versus launcher smoke SRI 0.355160 | Distinct request records; identical input/settings are not established by the launcher summary |
| MASD 0.1458, 0.3794, 0.4910 | Original baseline, rejected fixed half-scale intervention, and later trained candidate respectively |
| Test “once” wording in old workflow tables | Selection used validation; test inference was subsequently reproduced and explored, so do not claim it was literally evaluated only once ever |
| Sources added without corresponding saved output | Script existence is not proof of execution; cite actual output artifacts for completed analyses |

This handoff resolves the narrative for the report without rewriting the historical records.

## 19. Environment, startup and reproduction guidance

Recorded tested environment: Windows, Python 3.12.4, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, RTX 4050 Laptop GPU, active OpenCV headless 5.1.0. Dependency files record more exact installed versions. Training is GPU-oriented; the app's CPU fallback was tested.

From the project root, launch the currently requested experimental app:

```powershell
.\run_app.bat
```

For the original baseline in a PowerShell session, clear a possible inherited override and start Python directly:

```powershell
Remove-Item Env:CVPRO_CKPT -ErrorAction SilentlyContinue
python app/server.py
```

Default local URL: `http://127.0.0.1:8000`. Close/restart an existing app process to change the loaded model. Optional arguments include `--no-browser` and `--port`.

For an independent fresh test run without the earlier temporary-directory/cache issue, choose a **new** workspace temp directory:

```powershell
python -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp results/pytest_report_review_new
```

Recorded audit command families include:

```powershell
python -B scripts/audit_dataset.py
python -B scripts/verify_numbers.py --output results/audit_20261207/verify_numbers.md
python -B scripts/audit_experiments.py --stage framing
python -B scripts/audit_experiments.py --stage colour
python -B scripts/audit_experiments.py --stage benchmark
python -B scripts/audit_experiments.py --stage matching
python -B scripts/audit_statistics.py
python -B scripts/final_check.py --out results/audit_20261207
```

These are documentation of workflows, not instructions to rerun them merely to write a report. Some overwrite their dated outputs. Original prepare/train/evaluate/downstream scripts write standard artifacts; new experiments need deliberate output management and preservation. Use existing evidence for the report unless a specific new verification is required.

Fresh isolated installation, other machines, Firefox/Safari, native OS gestures and independent real-camera validation remain untested. Local inference needs the checkpoint and relevant local assets; offline matching reproduction additionally needs the existing ResNet50 weights. Dataset/private-photo redistribution is not automatically authorised by possession of this project folder.

## 20. Remaining limitations and appropriate future work

### Completed scope

The original baseline implementation, audit corrections, documented analyses, controlled robustness follow-up, saved-photo review and user-requested experimental batch activation are complete according to the saved evidence. This does not mean the broader research problem is solved.

### Limitations to state in the final report

1. Only two baseline seeds and 15 epochs per run; no trained five-fold CV.
2. Different capacity and pretraining across architectures.
3. Proxy rather than direct preprocessing selection for ResNet34.
4. Very small foreground regions in UBIPr and observed annotation problems.
5. Legacy cache provenance remains partially unknown despite sampled agreement.
6. Original external generalisation is poor; candidate improves it but remains unreliable on many images.
7. Synthetic annotation-guided crops do not substitute for independent real-camera validation.
8. Softmax confidence and engineering safeguards are uncalibrated.
9. Colour depends on region accuracy, illumination and white balance; no clinical labels/calibration.
10. Generic iris features yield high EER; no secure biometric deployment.
11. The saved uploaded image lacks annotation/clinical grading and may be re-encoded.
12. Environment/browser verification is bounded to the recorded setup.

### Justified future work

- Establish consented, subject-separated real-camera development and untouched holdout datasets.
- Evaluate the candidate under those independent capture conditions before making wider reliability claims.
- Calibrate rejection/quality decisions using labelled segmentation correctness, measuring both rejection coverage and accepted-error rate.
- Investigate wider controlled framing/augmentation protocols without tuning on repeatedly inspected test/MASD outcomes.
- Improve iris-specific alignment/normalisation and features if matching becomes a substantive research objective.
- Validate an isolated installation and additional browsers/machines for distribution.

Disease classification, production authentication, broad architecture replacement and retraining every baseline configuration were not accomplished by this work and should not be implied.

## 21. Suggested final academic report structure

1. Title, team details and abstract with the achieved scope.
2. Introduction: segmentation motivation and bounded downstream uses.
3. Related work: U-Net, Attention U-Net, ResNet transfer learning, glare/inpainting, iris segmentation/matching. Verify references and dataset citations separately; this handoff is not a literature search.
4. Dataset analysis: annotation mapping, pupil convention, subject partitions, class imbalance and MASD exclusions.
5. Methodology: preprocessing, three architecture families/five configurations, loss, augmentation, training and selection.
6. Baseline results: ablation, per-class metrics, post-processing, qualitative failures and external transfer.
7. Downstream experiments: colour agreement and iris matching, including consistent-session controls.
8. Independent audit: preservation, leakage/numerical checks, implementation corrections, app improvements and uncertainty.
9. Close-up failure and robustness follow-up: root cause, safeguards, matched controls, frozen selection, results and remaining failures.
10. System implementation: FastAPI/frontend, input handling, views, exports, checkpoint attribution and current launcher.
11. Verification: staged test evidence, reproduction, browser checks and execution limits.
12. Discussion: what improved, what did not, confounders, negative findings and claim boundaries.
13. Conclusion and future scope.
14. References and appendices: detailed metrics, configuration, test/evidence map and reproduction commands.

### Suggested overall conclusion

The project implements and evaluates a complete sclera/iris segmentation workflow with proof-of-concept colour measurements and iris matching. The original study selects a raw-input ResNet34 U-Net with test foreground mIoU 0.8002 ± 0.0006 across two seeds. Independent auditing preserves those results while correcting application, data-loading and measurement-handling defects and clarifying evaluation limits. A later matched fine-tuning experiment substantially improves synthetic close-up segmentation, reaching 0.8180 close-view test mIoU while maintaining native test mIoU near 0.8014. External and qualitative checks still show incomplete sclera coverage and accepted incorrect masks. The updated batch application therefore exposes the candidate as experimental, and the evidence supports a segmentation research demonstration rather than validated clinical measurement or biometric authentication.

### Compact contribution statement

**Original project:** dataset discovery and preparation, subject-disjoint splits, preprocessing, model implementations, ten baseline training runs, evaluation, colour/matching experiments, original figures/report and app.

**Audit/update contribution:** independent evidence checks and preservation, implementation corrections, stricter/clearer measurement handling, richer app inspection/comparison, additional controls and uncertainty analysis, expanded testing/documentation, controlled close-up fine-tuning and evaluation, and explicit experimental launcher activation.

**Current handoff contribution:** consolidates the above from available records and freshly confirms artifact preservation; it does not claim to recreate unavailable conversations or provide exact commit-level authorship.
