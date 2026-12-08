# Final verification

**Launcher update (8 December 2026):** at the user's subsequent request, `run_app.bat` now loads the improved close-up candidate as an experimental model. The upload page identifies it accordingly, and published tables remain labelled as baseline results. The original selector is preserved for direct Python startup. This supersedes the earlier decision to retain the baseline for the batch launcher; the measurement limitations below still apply.

**Follow-up completed (8 December 2026):** the controlled framing experiment finished all four eight-epoch runs, full validation, fixed-candidate evaluation, safeguard audit and visual review. Both seeds passed the frozen validation requirements. Synthetic close-up test mIoU improved from 0.0637 to 0.8180; native test mIoU changed from 0.8006 to 0.8014. Visual review still finds substantial missed sclera on the saved failure photo, and 1,103 of 2,569 accepted MASD readings have sclera IoU below 0.5. Retain the baseline app selector: this candidate demonstrates framing robustness, but does not resolve reliable colour measurement on arbitrary uploads. See [the evidence report](results/robustness_20261208/report.md) and [PROGRESS.md](PROGRESS.md). Historical checks below describe the baseline.

## Subsequent user-image failure — 8 December 2026

**The redness output is not reliable on arbitrary close-up uploads.** A user-supplied 554×554 eye photo reproduced a concrete failure after the checks below: the model labelled part of the grey iris as sclera while missing the visibly red sclera on both sides. It returned SRI **0.342310**, LAB a* **1.150844**, and `valid=true` from 948 model-resolution pixels. No measured sclera pixels were excluded as glare. This is a segmentation/measurement-region failure, not evidence that the visible sclera has little redness.

The app already detected two substantial iris components but only displayed a warning. The safeguard now withholds SRI/LAB when this existing fragmentation condition occurs, including when post-processing hides fragmentation. Wording no longer assumes that multiple components mean two actual eyes. The gauge description now describes measured-pixel comparisons rather than whole-eye redness severity. This does **not** repair the predicted mask or guarantee that other incorrect masks will be detected.

Verification after this change: **39 tests passed**; the exact user image produces an unavailable reading with an explicit fragmentation reason; a normal supplied sample still produces a measurement; targeted Chromium checks had zero console/page errors. The live app was restarted with the correction. Before/after responses, overlays, screenshots and test evidence are in [results/red_eye_review_20261208](results/red_eye_review_20261208/). No checkpoint, baseline metric or training data was changed.

**Revised presentation qualification:** present the documented segmentation research and downstream feasibility experiments, and include this failure case. Do not claim reliable red-eye measurement on arbitrary uploaded images. Earlier passing tests established correctness on their tested cases; they did not establish generalisation to this photo. Further improvement requires controlled model/data development and independent evaluation, not increasing the displayed score or tuning to this one image.

## Final presentation decision — 8 December 2026

**YES: present this project as an undergraduate computer-vision segmentation study with proof-of-concept ocular colour indicators and an iris-matching experiment.** No presentation-blocking failure was found in the fresh checks below. This is a technical readiness assessment for the tested local environment, not a guarantee of marks or approval by the examiner.

The corrected project brief explicitly defines the downstream uses as proof-of-concept measurements, not validated clinical or security systems (Section 1), and expects a modest biometric matching result (Section 4.3). The master prompt's Phase 8 explicitly requires FastAPI and a custom frontend instead of Streamlit. The implemented scope is consistent with those requirements. Both local PDFs were re-read for this decision.

### Fresh verification evidence

Evidence directory: [results/final_validation_20261208](results/final_validation_20261208/).

| Check | Result |
|---|---|
| Complete unit/API/regression suite | **38 passed**, including CPU fallback, upload rejection, sample binding, model comparison, cache mutation, GPU prefetch and fp16 gradient scaling |
| Subject separation | **PASS**: 183 training / 39 validation / 39 test subjects, no overlap |
| Full selected-checkpoint evaluation | **PASS**: all 1,560 test images; mIoU **0.8006**, maximum difference in checked aggregate metrics **0.0000094** |
| Independent numerical checker | **PASS**: tables agree with per-image files; 60 raw-image reconstructions agree within the checker's tolerance (mean absolute IoU difference 0.0005; maximum 0.0056); colour and historical matching/MASD tables also checked |
| Clean server startup and inference | **PASS**: ready in 29.6 seconds; 6/6 real-image requests succeeded; median model inference 35.4 ms in this run |
| Chromium browser workflow | **PASS**: 45 screenshots, desktop/laptop/phone, light/dark themes, zero console/page errors, comparison, sample/upload paths, opacity and class toggles |
| Browser input/export/network checks | **PASS**: synthetic drop/paste events, four verified image/JSON downloads, no external browser requests with non-local requests blocked |
| Manual visual review | Fresh desktop-light and phone-dark result screens inspected; outputs, warnings and controls readable |
| Deliverables and preservation | All seven report figures and checked supporting files present; all ten checkpoint hashes and baseline result bytes unchanged |

Raw evidence: [full checks](results/final_validation_20261208/final_check.md), [independent numerical verification](results/final_validation_20261208/verify_numbers.md), [browser report](results/final_validation_20261208/ui/ui_report.json), [artifact check](results/final_validation_20261208/artifact_check.json), [preservation check](results/final_validation_20261208/preservation.json).

Executed the full checker with a unique workspace pytest temporary directory and the cache plugin disabled to avoid the previously identified system-directory permission issue. No tests were skipped to obtain the result. No retraining, threshold tuning, dependency changes or baseline replacement was done for this validation. The existing demo at `http://127.0.0.1:8000` also returned healthy CUDA status.

### What to claim in the presentation

“Our system segments sclera and iris from single-eye photographs, derives non-diagnostic sclera colour indicators, and evaluates iris-crop matching as a feasibility experiment.”

Show the segmentation and colour/crop outputs live; present biometric ROC/EER from the offline experiments. Distinguish the deployed checkpoint mIoU **0.8006** from the two-seed mean **0.8002 ± 0.0006**. IoU is overlap, not a percentage of patients diagnosed correctly. The consistent-session matching control has **33.89% EER**, and external MASD sclera IoU is **0.1458**. These are limitations to explain, not results to hide.

Do not present disease classification, reliable authentication, general-purpose eye detection or dependable performance on arbitrary phone photos as achieved features. No clinical labels or independent smartphone holdout were evaluated. Two seeds and 15 epochs limit the strength of the experiment. The legacy cache still warns that its historical build provenance is unavailable; sampled reconstruction and fresh numerical checks do not establish full provenance.

Present on this tested laptop and rehearse the supplied sample plus one difficult case. A clean-machine installation, Firefox/Safari, native OS clipboard/drag gestures and OS-wide network isolation remain untested. Browser network blocking only covers browser traffic while the local server remains available. Submission format and any data-redistribution permission still require the team's check.

## Earlier audit record

Original full audit: 7 December 2026. Follow-up runs are recorded in [PROGRESS.md](PROGRESS.md); the browser details below reflect the latest saved browser report.

## Executed commands

```powershell
python -B -m pytest -q tests --tb=short
python -B scripts/verify_numbers.py --output results/audit_20261207/verify_numbers.md
python -B scripts/audit_dataset.py
python -B scripts/audit_experiments.py --stage framing
python -B scripts/audit_experiments.py --stage colour
python -B scripts/audit_experiments.py --stage benchmark
python -B scripts/audit_experiments.py --stage matching
python -B scripts/audit_statistics.py
python -B scripts/final_check.py --out results/audit_20261207
python -B scripts/audit_browser.py
python -B scripts/make_audit_documents.py
python -B scripts/make_report.py
```

# Final checks (generated by scripts/final_check.py)

- [x] **pytest (core + API)**: PASS - 37 passed in 23.49s
- [x] **no subject in two splits**: PASS - 183/39/39 subjects
- [x] **test evaluation reproduces from saved checkpoint**: PASS - resunet34_raw seed 0: mIoU 0.8006 vs reported 0.8006 (max diff 3.6e-05)
- [x] **app starts from a clean process**: PASS - 21.8s to ready, device NVIDIA GeForce RTX 4050 Laptop GPU
- [x] **app segments real test images**: PASS - 6/6 ok, inference 13.7 ms median
- [x] **UI screenshots + browser end-to-end test**: PASS - 45 screenshots, e2e passed=True, console errors=0

Overall: ALL PASSED


Latest browser report: 45 screenshots, end-to-end passed=True, console errors=0. Screenshot files and actual downloaded artifacts are in `results/audit_20261207/ui/`. Browser checks exercise sample/upload paths, all result views, model comparison, opacity, class toggles, annotated/unannotated distinction, desktop/laptop/phone layouts in both themes, and image/JSON downloads. Only Chromium was executed.

Synthetic drag/drop and paste events exercised the browser handlers with a real local image; both returned successful segmentation responses. Native OS clipboard and drag gestures were not automated.

The end-to-end browser run blocked non-local requests from initial page load onward; 0 external requests were observed. This checks browser network independence while the local server remains reachable; it does not simulate an OS-wide network disconnection or block server-side traffic.

## Failures found during work

- Initial sandbox could not enter the project directory; read/run commands used approved escalation. No project files were deleted.
- First new regression run: 2 failed, 29 passed. Pillow PNG EXIF access consumed the reader before verify(); fixed by verifying a fresh reader. Next run: 31 passed.
- First model-comparison collection failed because the form field name model_config conflicts with Pydantic's configuration attribute. Renamed comparison_config; the complete suite then passed.
- These failures were fixed, not hidden by removing tests. Browser screenshot capture was then stabilised against scrolling and animation, and the original-resolution crop correction was rechecked through browser downloads.

## Evidence and preservation

Independent numerical checks all passed (`results/audit_20261207/verify_numbers.md`). Dataset/checkpoint checks, exploratory results, and baseline hashes are saved alongside them. Baseline result changes detected: []. Checkpoint hash changes since the audit: []. No training, dataset relabelling, test exclusions for segmentation, split changes, external publication, or dependency upgrades occurred.

## Environment and limits

Windows, Python 3.12.4, PyTorch 2.5.1+cu121, RTX 4050 Laptop, active OpenCV 5.1.0. CPU inference was exercised. requirements.txt and requirements-tested.txt pin the installed versions; a new isolated installation has not been performed. The existing global environment contains both OpenCV distribution metadata entries; the reproducible requirements select only the active headless build to avoid duplicate cv2 providers.

Legacy caches lack build manifests. Fresh comparisons matched 64 samples per dataset; full historical provenance is not established. New builds create validation manifests. Dataset redistribution permissions were not supplied, so no redistribution package was created. No consented smartphone holdout, calibrated confidence study, new training, clinical evaluation, iris-specific recognition system, Safari/Firefox run, or five-fold training was performed.

## Submission readiness and illustrative assessment

Core assigned deliverables are ready for a local undergraduate demonstration, subject to the team's rehearsal and submission-format/data-permission checks. The system is not ready for clinical or security use. The original brief's Streamlit request is superseded by the supplied master prompt's hand-built app requirement. The assigned title is retained with explicit limitations.

Illustrative rubric, not the university's official rubric: methodology/data integrity 6/7; controlled experiments and reproducibility 6/7; CV understanding and analysis 5/6; working demo/testing 5/6; reporting and defence 4/4: **26/30**. Remaining deductions reflect narrow domain generalisation, two seeds, short training, proxy preprocessing selection, uncalibrated rejection and weak matching. No grade is guaranteed.

The genuine improvements are correctness, failure handling, tests, comparative evidence and an honest presentation. The novelty is task-specific integration and experimental analysis of established methods. Avoid further checkpoint changes, test-driven tuning, wholesale library upgrades or cosmetic rewrites before the demonstration.
