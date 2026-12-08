# PROGRESS

Project start: 2026-11-27 11:10.

Current status (8 December 2026): the baseline implementation, independent audit and controlled close-up robustness follow-up are complete. At the user's subsequent request, `run_app.bat` now starts the improved close-up candidate with an experimental notice. Direct Python startup retains the original baseline default. Visual review and external evaluation still show measurement-region failures. See the final entry below; earlier completion entries describe the baseline only.

## Phase 0 - environment, GPU, discovery - DONE (11:20)
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB, driver 610.88; PyTorch 2.5.1+cu121, CUDA 12.1, bf16 supported.
- `results/gpu_check.txt`: matmul + conv in fp32/bf16/fp16 on cuda:0, all finite.
- At 11:11 the laptop was on battery (Balanced plan); GPU clocks capped at ~1.1-1.5 GHz. On AC from ~12:05: ~2.1-2.3 GHz.
- `get_device()` raises without CUDA; `seed_everything()` used everywhere; every log prints the device.

## Phase 1 - data audit - DONE (11:35)
- `results/data_audit.md`, `figures/audit_overlays.png` (20 UBIPr + 4 MASD overlays, inspected).
- Mapping 85 iris / 170 sclera / 255 eyebrow / 0 rest; pupil not in iris label; sclera split in 2 patches in 61.6 % of masks.
- MASD: 2,606 images / 2,614 masks, 2,595 pairs, 2,591 binary {0,255}; 2,584 usable after dropping size mismatches, non-binary and empty masks.

## Phase 2 - preparation and splits - DONE (11:45)
- `data/splits/{train,val,test,fold0-4}.txt`; `results/split_stats.md` (no subject overlap, every class in every split).
- Cache at `~/cv_pro_cache` (raw + preprocessed, 288 x 416).

## Phase 3 - preprocessing - DONE (11:50)
- `src/preprocess.py`; `figures/glare_debug.png` (24 rows incl. 12 worst cases) inspected twice; thresholds tightened (DECISIONS #8); `results/glare_check.txt`.

## Phase 4 - models, loss, metrics, training - DONE (12:15)
- `src/models.py`, `src/losses.py`, `src/metrics.py`, `src/data.py` (RAM cache + threaded pinned prefetch + GPU augmentation), `scripts/train.py`.
- Tests: `python -m pytest -q tests` -> 9 passed (loss, metrics on hand-made masks, split leakage, augmentation alignment, model shapes).
- Overfit 16 images: Attention U-Net val IoU 0.91 (sclera 0.91, iris 0.91) after 300 steps -> PASS.
- 1-epoch smoke: U-Net 78 s/epoch (109 img/s), Attention U-Net 109 s (79 img/s), ResNet34 U-Net 120 s (70 img/s); GPU util 98-99 %.

## Phase 5 - experiments - RUNNING (since ~12:15)
- `python scripts/run_queue.py --seeds 0 1 2` -> `runs/queue_log.txt`.
- 12:23 queue started (seed 0 of all five first). U-Net raw ~105 s/epoch: GPU thermally limited to ~1.1 GHz (throttle reason SW thermal slowdown) after the first epochs.
- 12:47 fan set to max by user: GPU back to ~2.5 GHz, ~57 s/epoch for U-Net.
- 13:12 switched to 20 epochs (DECISIONS #17); queue restarted.

## Built while training runs (12:15-12:45)
- `src/postprocess.py` (+ 2 tests), `scripts/evaluate.py`, `scripts/figures.py`, `src/downstream.py`, `scripts/downstream.py`,
  `scripts/summarize_results.py`, `scripts/make_report.py`.
- Web app: `app/server.py` (FastAPI), `app/static/` (hand-written HTML/CSS/JS), `run_app.bat`; `tests/test_api.py` 8 passed
  (against the smoke checkpoint).
- UI loop rounds 1-2 with Playwright (dev checkpoint): fixed a 500 on NaN redness (no sclera), button alignment, pipeline
  arrows, grid card offset, Run-card label wrapping, phone horizontal overflow (grid min-content), phone sample strip.
  E2E upload test passed, no console errors. Final screenshots will be retaken with the trained model.
- README.md written. graphify code graph built (graphify-out/, git-ignored).
- 13:18 resume bug fixed (RNG state loaded onto GPU; now .cpu()), queue restarted: 15 epochs x seeds 0,1 (DECISIONS #18). ETA ~16:15.

## Phases 6-9 on seed 0 - DONE (14:49-15:20)
- Seed 0 of all five finished 14:49. Model 5 = resunet34_raw (val: raw 0.7991 > prep 0.7978).
- `scripts/evaluate.py`: test mIoU 0.79-0.80 for all models, test ~ val (no leakage sign); best (by val) resunet34_raw 0.8006; post-processing -0.0003 on val -> OFF.
- MASD sclera IoU 0.146 (precision 0.91, recall 0.15): the model misses most of the large close-up sclera (scale mismatch).
- Failure figure inspected: 4 of the 5 worst are annotation problems (empty or misplaced GT); 12 test images have empty GT. Causes written to results/failure_causes.json.
- Downstream: SRI r = 0.939 pred vs GT; matching EER 33-37 % (modest, as expected).
- `scripts/final_check.py`: ALL PASSED (20 tests, split check, reproduction diff 1.2e-05, app clean start, 6/6 images, 42 screenshots, e2e, 0 console errors).
- UI round 3 with the trained model: fixed gauge value overlapping the needle, small images not filling the viewer, phone tab strip / stage strip.
- Seed 1 training (started 14:49) -> then re-run evaluate / figures / downstream / summarize / make_report / final_check.
- 15:58 queue stopped by Claude Code (system low on memory, not a code error); resumed 16:06 from checkpoint after user's go-ahead.

## FINAL (17:40) - DONE
- All 10 runs (5 models x seeds 0, 1; 15 epochs) finished; evaluate / figures / downstream / summarize / make_report re-run on both seeds.
- Report verdicts made stricter: a difference counts only if > max(2 x seed spread, 0.002 mIoU).
- `scripts/verify_numbers.py`: ALL CHECKS PASSED (independent recomputation from raw files, table consistency, no leakage, 15 epochs/run).
- `scripts/final_check.py`: ALL PASSED (20 tests, split check, reproduction diff 2e-05, clean app start, 6/6 images, 42 screenshots, e2e, 0 console errors).
- Last UI fix: KPI card alignment on the results page.
- 18:10 UI redesign: hero with live model showcase + stats from result files; About page, names and team number removed from the app; pipeline moved to the results page. final_check ALL PASSED again.

## Independent audit ? 2026-12-07 (in progress)
Baseline backup created; 20 current tests passed; local CUDA app started; source audit underway. See PROJECT_AUDIT.md and results/audit_20261207. No retraining started.

### Resumed audit - 2026-12-07
- Fixed upload orientation/dimension checks, bounded reads, sample ground-truth binding, padding exclusion and colour support checks, raw-input captions, GPU prefetch cleanup/errors/stream lifetimes, and fp16 gradient scaling. Added cache manifests for future builds; legacy caches remain unchanged and warn explicitly.
- Regression suite: initial PNG verification issue found and fixed; 31 tests passed in 15.35 s before adding model comparison.
- Independent baseline numerical verification passed, output in results/audit_20261207/verify_numbers.md.
- All 11,018 UBIPr pairs decoded; no pairing/dimension/mapping errors, exact cross-split duplicates, or dHash <= 2 cross-split candidates. Sampled 64 entries per dataset: raw/mask/preprocessed/glare cache arrays match reconstruction exactly. Checkpoint metadata verified for all ten runs.
- Fixed half-scale framing: MASD sclera IoU 0.1458 -> 0.3794; UBIPr validation sample 0.7533 -> 0.3082. Exploratory only, not deployed. Baseline checkpoint and results preserved.
- Colour analysis and comparable CPU/GPU benchmarks executed. Consistent-session matching controls, browser checks, and submission documentation are next.

## Audit completion and follow-up — 8 December 2026

- Reconciled the earlier progress entry with the completed 7 December audit: matching controls, subject-bootstrap analysis, browser verification and submission documents were already saved. The full audit is documented in `PROJECT_AUDIT.md`, `BASELINE_COMPARISON.md` and `FINAL_VERIFICATION.md`.
- Fresh browser run: `python -B scripts/audit_browser.py` passed with 45 screenshots across desktop/laptop/phone and both themes, no console errors, four verified downloads, and successful synthetic drop/paste upload events. Non-local browser requests were blocked from initial page load; none were observed. This does not test native OS gestures or OS-wide/server-side network isolation.
- Fixed `scripts/make_audit_documents.py` to derive gesture/network coverage from the saved browser evidence instead of incorrectly reporting those checks as unexecuted. Regenerated audit documents and distinguished the original full audit from later follow-up runs.
- Fresh `scripts/verify_numbers.py --output results/audit_20261207/verify_numbers.md` run passed all checks, including independent raw-image metric reconstruction, table consistency and downstream numerical checks.
- Initial pytest run: 37 passed, one fixture setup error because the existing system temporary directory was inaccessible; the existing pytest cache was also unwritable. Reran with a unique workspace temporary directory and the cache plugin disabled: **38 passed in 22.31 s**. Evidence: `results/audit_20261207/pytest_followup_20261208.txt`. Command: `python -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp <fresh-workspace-temp-directory>`.
- Added a source-linked numerical reference table to `VIVA_PREPARATION.md`, distinguishing seed-0 deployment metrics, two-seed averages, exploratory framing results and matching limitations.
- Regeneration rechecked baseline result bytes and checkpoint hashes: no changes detected (`results/audit_20261207/baseline_preservation.json`). No retraining or dependency upgrade was performed.
- Remaining human steps: rehearse `DEMO_CHECKLIST.md`, confirm the required submission format and check dataset redistribution permissions if packaging data. Clean-machine installation, other browsers, native clipboard gestures and new external-domain validation remain outside the executed checks.

## Final presentation validation — 8 December 2026

- At the user's request, reran the complete `scripts/final_check.py` workflow into `results/final_validation_20261208/`: 38 tests passed, subject splits disjoint, all 1,560 test predictions reproduced the reported aggregate metrics within 0.0000094, clean server startup passed, 6/6 smoke images passed, and 45 browser screenshots/end-to-end checks passed with zero console errors.
- Reran the independent numerical checker into the same directory; all checks passed. Verified four downloaded files and synthetic drop/paste flows with external browser requests blocked. Inspected fresh desktop and phone screenshots.
- Verified all ten checkpoint hashes and preserved baseline result bytes; no changes. All seven figures referenced in REPORT.md and the checked supporting deliverables exist.
- Re-read the corrected brief and the master prompt. The requested downstream scope is explicitly non-clinical indicators and a modest matching experiment; FastAPI is the required demo implementation in the master prompt.
- Final decision: **YES, ready to present on this tested laptop within the stated undergraduate research/demo scope.** Detailed evidence, claim boundaries and remaining rehearsal/setup limits are recorded at the top of `FINAL_VERIFICATION.md`. The existing port-8000 app remained healthy.

## User-supplied close-up redness failure — 8 December 2026

- Reproduced the low reading on the user's 554×554 image: SRI 0.342310 and LAB a* 1.150844 from 948 pixels. Visual inspection shows predicted sclera inside the grey iris while the red side regions are missed. No measured pixels were removed by glare exclusion. Saved original response/overlay evidence in `results/red_eye_review_20261208/`.
- Promoted the existing multiple-substantial-iris-components warning to a colour-suppression reason in `src/quality.py`, using raw predictions so cleanup cannot hide the condition. Corrected the message to allow fragmented segmentation rather than implying two eyes. Clarified gauge wording: comparisons concern measured pixels and do not establish redness severity.
- Added a regression covering confident sclera plus fragmented iris, with post-processing both enabled and disabled. Complete suite: **39 passed**. Browser/API checks on the actual user image confirm colour is withheld; a normal supplied sample still shows measurements; zero browser errors. Restarted the live app on port 8000.
- This is a safeguard, not a segmentation/generalisation fix. Revised `FINAL_VERIFICATION.md` to record the failed external example and qualify the earlier presentation verdict. No model retraining, checkpoint change or baseline result change.

## Close-up robustness experiment resumed — 8 December 2026

- Recovered work newer than the previous log entry: `src/framing.py`, `scripts/train_robustness.py`, `scripts/evaluate_robustness.py`, `scripts/audit_quality_gate.py`, and the frozen protocol in `configs/robustness_20261208.json` / `runs/robustness_20261208/protocol.json`.
- The completed safeguard audit covers all 1,704 UBIPr validation images and 2,584 usable MASD images. On MASD, 1,278 readings pass the current safeguards; 1,244 of those have sclera IoU below 0.5. This demonstrates that passing the safeguards does not certify segmentation correctness. IoU 0.5 is a descriptive reporting bin, not a tuned inference threshold. Full evidence: `results/quality_gate_audit_20261208/summary.json` and per-image CSVs.
- Found no active Python training process. The saved mixed-crop seed-0 run contains four completed epochs. Resumed from `last.pt`, including optimiser/scaler and Torch RNG state, using the existing training protocol. Log: `runs/robustness_20261208/resume_20261208.log`.
- Fresh complete test suite: **44 passed in 95.79 s**, including the five framing tests. Command: `python -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp results/pytest_resume_20261208_1107`. CUDA availability confirmed on the RTX 4050.
- Protocol: eight additional epochs for each of two matched seeds, mixed native/cropped training versus native-only controls. Keep subject splits fixed; exclude the user photograph, MASD and test images from training and checkpoint selection. Check full native/close/medium validation views before any fixed-candidate test comparison. Synthetic annotation-guided crops are a framing stress test, not independent smartphone validation.
- Training, full validation, fixed-candidate evaluation and the final close-up review remain in progress. Baseline checkpoints and deployed selector remain unchanged.
- Hardened full-validation preflight to reject altered frozen split/baseline hashes and incomplete or inconsistent matched controls before evaluation starts. Five new regression tests passed (225.90 s while training was active); the earlier full suite had 44 passing tests.
- Added `scripts/complete_robustness.py` to run full validation, then (only for an eligible frozen candidate) holdout evaluation, the whole-dataset safeguard audit and the saved failure-preview review. A waiting process will invoke it when the resumed trainer exits; a partial or failed training run is rejected by preflight. Completion log: `runs/robustness_20261208/completion_20261208.log`; machine-readable status: `results/robustness_20261208/completion_status.json` once evaluation starts.
- Added `scripts/summarize_robustness.py`, which generates `results/robustness_20261208/report.md` from saved evidence. `scripts/review_robustness_closeup.py` checks the validation-selected checkpoint hash before reviewing the saved app preview and explicitly records the re-encoding limitation. Neither script changes the deployed selector.
- Three additional orchestration tests passed: an ineligible candidate skips downstream review, an eligible one follows the required sequence, and a failed validation stops the workflow while preserving failure status.
- Corrected app result attribution for custom checkpoints: `/api/model-info` now identifies whether the active checkpoint matches the published baseline. The hero/result labels explicitly identify baseline study metrics, and an override displays a provenance notice. Two targeted API tests and JavaScript syntax validation passed. Four desktop/phone Chromium checks passed with zero browser errors; override metadata was mocked to test presentation only, not candidate inference. Evidence: `results/robustness_20261208/model_identity_ui/`. The phone override screenshot was visually inspected, and the temporary port-8798 test server was stopped.

## Close-up robustness follow-up completed - 8 December 2026

- All four matched runs finished eight additional epochs. Full validation qualified both mixed-crop seeds; seed 0 was selected using validation only. Validation, fixed-candidate holdout, whole-dataset safeguard audit and saved-preview inference all completed successfully.
- Selected-candidate test mIoU: native 0.8014 (baseline 0.8006), close 0.8180 (baseline 0.0637), medium 0.8014 (baseline 0.6975). The framing views use annotation-guided crops and do not establish real-camera generalisation.
- Candidate MASD sclera IoU is 0.4910, but 1,103 of 2,569 accepted readings still have sclera IoU below 0.5 (42.9%). The safeguards remain uncalibrated.
- Inspected the original saved preview, both overlays and masks, and candidate measurement mask. The candidate locates the iris and adjacent sclera more plausibly, but misses large red sclera regions toward both corners. Its SRI 0.421126 uses only 1,340 pixels; the higher value does not establish a correct whole-eye measurement. Saved observations and artifact hashes: `results/robustness_20261208/closeup_review/visual_review.json`.
- Decision: retain the default baseline selector. Record the candidate as an experimental framing improvement; do not claim the reported arbitrary-upload failure is fully resolved. New real-camera validation and calibrated rejection remain future research, not unfinished work in this frozen experiment.
- Fresh complete regression suite: **53 passed in 48.12 s**. Command and result: `results/robustness_20261208/final_tests.txt`. Independently checked all 27 validation/test per-image tables for complete split membership and agreement with reported means. All ten baseline checkpoint hashes, preserved result bytes, frozen split hashes and selected-candidate hash passed: `results/robustness_20261208/final_evidence_check.json`.
- Updated the report generator to retain the completed visual review, regenerated the evidence report, and reconciled README, FINAL_VERIFICATION and IMPROVEMENT_PLAN with the completed outcome. No additional training, threshold tuning or checkpoint promotion was performed in this continuation.

## Updated batch launcher - 8 December 2026

- User requested that every batch launch use the updated version. `run_app.bat` now sets a local checkpoint override for `runs/robustness_20261208/mixed/seed0/best.pt`, checks that it exists, and identifies it as experimental. This supersedes baseline retention for the batch launcher; original research tables and `results/best_model.json` remain intact.
- Added a visible experimental-model notice beside the upload area. Existing results-page provenance still distinguishes the loaded candidate from published baseline metrics. Startup prints the full checkpoint path.
- Corrected the launcher's Python detection: `where python` falsely reported absence in this environment even though Python ran; now checks `python --version` directly.
- Candidate API suite: **16 passed in 40.88 s**. JavaScript syntax check passed. Launched the actual batch file from the parent directory with an intentionally invalid inherited checkpoint; it correctly selected the candidate. Confirmed checkpoint hash, saved-photo upload, experimental notice, results provenance, desktop/phone layout with no horizontal overflow and zero browser errors. Inspected the phone screenshot.
- Evidence: `results/robustness_20261208/launcher_verification/`. Initial process-tree cleanup timed out; stopped only the verified temporary test server and launcher and confirmed port 8799 closed. Close an existing app window before running the updated batch file on port 8000.
