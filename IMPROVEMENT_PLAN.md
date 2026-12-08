# Prioritised improvement plan

The baseline models, splits and result tables remain the reference. The original audit in `results/audit_20261207/` did not retrain models. A subsequent close-up failure follow-up now has a frozen, separate training protocol in `configs/robustness_20261208.json`; status and evidence are in `results/robustness_20261208/report.md`.

| Priority | Change | Benefit | Complexity | Training | Outcome |
|---|---|---|---|---|---|
| Mandatory | Bind sample ground truth to actual sample bytes | Prevent invented upload scores | Low | No | Implemented and tested |
| Mandatory | EXIF orientation, dimension limits, bounded upload reads | Correct phone orientation and bounded decode allocation | Low | No | Implemented and tested |
| Mandatory | Exclude padding; require usable sclera support | Avoid misleading colour readings | Low | No | Implemented, with explicit invalid reasons |
| Mandatory | Fix CUDA prefetch stream ownership, failure propagation and cancellation | Avoid hangs and tensor reuse races | Medium | No | Implemented, CPU/GPU tests |
| Mandatory | fp16 GradScaler and resume state | Correct future fp16 training | Low | Future runs only | Implemented, finite-gradient/scaler tests |
| Mandatory | Explain model preprocessing and evidence limits | Correct demo and report claims | Low | No | Implemented |
| Mandatory | Independently verify data, caches, checkpoints and metrics | Defensible results | Medium | No | Audit evidence saved |
| Recommended | Explore fixed half-scale and two-scale inference | Test scale mismatch hypothesis | Medium | No | Executed; harms UBIPr, not deployed |
| Recommended | Subject bootstrap | Quantify subject sampling uncertainty | Low | No | Executed; does not replace seed uncertainty |
| Recommended | Consistent-session matching and unmasked crop control | Test protocol and background explanations | Medium | No | Executed; remains a weak feasibility experiment |
| Recommended | Colour Bland-Altman, contamination and median control | Expose bias/outliers and exclusions | Low | No | Executed; no clinical interpretation |
| Recommended | Error overlay, measurement overlay, model comparison, downloads | Useful academic demonstration | Medium | No | Implemented and browser tested |
| Recommended | Cache build manifests and pinned environment | Detect stale future builds | Low | No | Implemented; old cache provenance cannot be retroactively proved |
| Completed follow-up | Stronger scale augmentation, one configuration first | Learn wider framing tolerance | Medium | Yes | Frozen two-seed experiment completed; strong synthetic framing gains, residual external failures; baseline remains deployed |
| Optional | Camera-specific consented smartphone holdout | Test practical deployment | Medium | Possibly | No suitable consented data supplied |
| Optional | Calibrated confidence/quality classifier | Better rejection behaviour | Medium/high | Calibration/data | Existing warnings are engineering safeguards only |
| Optional | Iris normalisation and iris-specific embeddings | Better matching | High | Possibly | Low-resolution irises and academic scope limit justification |
| Not worth implementing now | Retrain every model, five-fold CV, new detectors, disease classifier, production authentication | Little defensible benefit without new data | High | Yes | Not undertaken |

Next controlled training proposal: one U-Net raw configuration with a wider, anatomically plausible scale distribution, fixed subject splits and validation-only selection. Establish a new subject-separated external development/holdout protocol before adaptation. Binary MASD masks cannot supervise iris negatives. Do not tune augmentation on the reported MASD audit scores and call them untouched test results.
