# Independent project audit — 7 December 2026

Status: completed for the supplied undergraduate project scope. No expensive training was started. Baseline tables, checkpoints, dataset files and splits are preserved. Future research recommendations are explicitly separated in IMPROVEMENT_PLAN.md.

## What the project actually does

One RGB single-eye image becomes a three-class semantic mask, an uncalibrated sclera colour reading, and an iris crop. Offline experiments compare five configurations and generic iris-crop features. It does not detect disease, establish identity securely, localise eyes in arbitrary full-face images, or certify segmentation correctness.

## Findings

| Severity   | Status               | Location                           | Evidence/problem                                                                                 | Fix/action                                                                             | Impact                                                        | Retraining                           |
|:-----------|:---------------------|:-----------------------------------|:-------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------|:--------------------------------------------------------------|:-------------------------------------|
| High       | Confirmed, fixed     | `app/server.py:368`                | Same-size unrelated uploads could acquire a sample annotation                                    | Exact sample-byte binding; mismatch API regression                                     | Trustworthy per-image scores                                  | No                                   |
| High       | Confirmed, fixed     | `app/server.py:43`                 | No decoded dimension cap; EXIF ignored                                                           | Header limits, bounded reads, orientation transforms and regressions                   | Robust input handling                                         | No                                   |
| Medium     | Confirmed, fixed     | `src/downstream.py:10`             | Padding included; any nonzero sclera support accepted                                            | App passes valid mask and 100-pixel support floor                                      | Suppress unsupported readings; common-subset values unchanged | No                                   |
| Medium     | Confirmed, fixed     | `app/static/js/app.js:320`         | Raw-model enhanced preview described as actual input                                             | Checkpoint-aware captions and explicit preview                                         | Accurate demonstration                                        | No                                   |
| High       | Confirmed, fixed     | `src/data.py:116`                  | Prefetch allocations lacked consumer stream registration; worker exceptions could hang iteration | record_stream, error propagation and cancellable queue; CPU/GPU regressions            | Future training/inference stability                           | No                                   |
| Medium     | Confirmed, fixed     | `scripts/train.py:82`              | fp16 fallback trained without gradient scaling                                                   | Scaler, finite loss guard and scaler checkpoint state                                  | Future fp16 reliability; historical bf16 unaffected           | No                                   |
| Medium     | Confirmed, mitigated | `src/cache_manifest.py:35`         | Legacy caches have no historical build provenance                                                | 64 fresh comparisons per dataset match; future manifests validate sources/config/files | Detect stale new caches; old provenance remains unknown       | No                                   |
| Low        | Confirmed, fixed     | `scripts/verify_numbers.py:47`     | NumPy boolean identity test could miss out-of-range metrics                                      | Use boolean value, not identity comparison                                             | Reliable numerical checker                                    | No                                   |
| High       | Confirmed limitation | `scripts/audit_experiments.py:59`  | MASD sclera IoU about 0.146                                                                      | Fixed framing experiment supports scale effect but harms validation; no deployment     | Honest domain limit and next experiment                       | Yes, if pursuing learned robustness  |
| Medium     | Confirmed limitation | `scripts/make_report.py:114`       | Model 5 preprocessing chosen via U-Net, not ResNet comparison                                    | Report as proxy; no causal pretraining claim                                           | Fair interpretation                                           | Only for a new controlled comparison |
| Medium     | Confirmed limitation | `scripts/train.py:163`             | Patience 15 and cap 15 make early stopping inactive                                              | Retain fair historical cap; report learning-curve gains                                | No false claim of convergence                                 | Only for new longer-run experiment   |
| Medium     | Confirmed limitation | `scripts/audit_experiments.py:209` | Historical cross-session row restricts only genuine pairs                                        | Separate controls require both pair classes cross sessions                             | More consistent matching protocol                             | No                                   |
| Medium     | Confirmed limitation | `src/quality.py:37`                | Softmax confidence and quality thresholds are uncalibrated                                       | Label safeguards; suppress clearly unsupported colour readings; no eye-detector claim  | Avoid overclaiming reliability                                | New data/calibration needed          |
| Low        | Confirmed, fixed     | `app/server.py:276`                | Small exported iris crops were upscaled despite full-resolution caption                          | Keep native crop pixels; expose dimensions                                             | Faithful crop export                                          | No                                   |

No confirmed critical-severity issue remains. Severity refers to this local research/demo scope, not a clinical deployment assessment.

## Independently checked evidence

- All 11,018 UBIPr images and masks decode, pair and match dimensions; raw values map to the documented classes. Subject/session/eye filename patterns validate.
- No cross-split identical file or decoded-image hashes. No dHash-distance <= 2 cross-split candidates. This screen is not exhaustive proof against all near duplicates.
- 11,018 split entries, 183/39/39 disjoint subjects; no left/right identity leakage by the declared IDs.
- Fresh raw, mapped-mask, enhanced and glare arrays exactly match 64 sampled entries per dataset. Full historical provenance and every cached byte were not verified.
- All ten checkpoint metadata records agree with logged best validation scores within log rounding, and every run has 15 epochs. Hashes are saved in dataset_audit.json.
- UBIPr median sclera fraction 0.0080; MASD 0.1079. Strong scale difference is measured; camera/lighting/protocol causes are not isolated.
- Architecture inspection confirms three logits, four scratch-network downsampling stages, skip attention and ImageNet-normalised inputs. Shape and finite-gradient tests cover all three families.
- Dice and CE include background; foreground metrics exclude it. Undefined precision/recall denominators are omitted rather than silently treated as perfect scores. Tables use sample standard deviation across two seeds.
- Read-only numerical verification passed. Full selected-checkpoint test reproduction and clean app/browser checks are recorded in FINAL_VERIFICATION.md.
- New colour, framing, matching, timing and bootstrap results are in BASELINE_COMPARISON.md. The old result files remain byte-for-byte equal to the preserved backup.

## Visual review

Inspected framing overlays from both datasets, colour analysis, desktop comparison/measurement views and phone dark results. The external close-ups occupy far more of the frame; the fixed half-scale experiment recovers some sclera but still misses regions. Qualitative success does not establish clinical or biometric validity.

## Assigned brief coverage

The corrected brief's segmentation, subject splits, five-model repeated ablation, glare/CLAHE, post-processing comparison, downstream colour, iris matching, qualitative/failure figures and demo are implemented. The master prompt explicitly replaces Streamlit with a hand-built web app, so FastAPI is an authorised deviation. The assigned title is retained with explicit non-diagnostic/non-security scope. Two seeds and 15 epochs are documented reductions; five-fold training was optional and was not performed. The copy contains 11,018 pairs rather than the nominal literature count; actual data govern this study.

## Remaining limits

No consented smartphone holdout, clinical labels, calibrated rejection model, fresh external holdout, or independently validated installation on a clean machine was available. Existing labels can be noisy, but apparent model failures were not removed or relabelled to raise scores. Broader near-duplicate algorithms and all-file MASD re-auditing were not repeated: MASD cache reconstruction sampled 64 cases and the framing experiment scored all 2,584 existing usable entries. See FINAL_VERIFICATION.md for the precise test scope.
