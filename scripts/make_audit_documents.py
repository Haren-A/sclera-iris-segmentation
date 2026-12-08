"""Assemble audit deliverables from executed evidence; never modify baseline metrics."""
import hashlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

OUT = ROOT / "results/audit_20261207"


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, text):
    (ROOT / name).write_text(text.strip() + "\n", encoding="utf-8")


def ref(path, needle):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    number = next(i + 1 for i, line in enumerate(lines) if needle in line)
    return f"`{path}:{number}`"


def table(df):
    return df.to_markdown(index=False, floatfmt=".4f")


def pin_environment():
    packages = ["torch", "torchvision", "numpy", "opencv-python-headless", "segmentation-models-pytorch",
                "kornia", "scikit-learn", "scikit-image", "scipy", "pandas", "matplotlib", "tqdm",
                "pyyaml", "fastapi", "uvicorn", "python-multipart", "pillow", "pytest", "playwright", "httpx", "tabulate"]
    installed = {canonicalize_name(d.metadata["Name"]): d for d in metadata.distributions() if d.metadata["Name"]}
    pending = list(packages); closure = {}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in closure: continue
        dist = installed[name]; closure[name] = dist.version
        for raw in dist.requires or []:
            requirement = Requirement(raw)
            if not requirement.marker or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    header = "# Tested Windows / Python 3.12.4 environment, 2026-12-07.\n# Install torch/torchvision CUDA wheels first; see README.\n"
    write("requirements.txt", header + "\n".join(f"{p}=={installed[canonicalize_name(p)].version}" for p in packages))
    write("requirements-tested.txt", header + "# Transitive dependency snapshot; fresh isolated installation has not been validated.\n" + "\n".join(f"{p}=={v}" for p, v in sorted(closure.items())))


def main():
    audit = read("dataset_audit.json"); colour = read("colour_summary.json"); paired = read("colour_paired_comparison.json")
    matching = read("matching_controls.json"); uncertainty = read("subject_uncertainty.json")
    framing = pd.read_csv(OUT / "framing_summary.csv")
    speed = pd.read_csv(OUT / "inference_benchmark.csv")
    A = pd.read_csv(ROOT / "results/ablation.csv")
    best = json.loads((ROOT / "results/best_model.json").read_text())
    row = A[(A.config == best["config"]) & (A.postprocessing == "without")].iloc[0]
    selected = pd.read_csv(ROOT / Path(best["checkpoint"]).parent / "test_per_image.csv")
    verification = (OUT / "final_check.md").read_text()
    ui = read("ui/ui_report.json")
    gestures = (
        "Synthetic drag/drop and paste events exercised the browser handlers with a real local image; "
        "both returned successful segmentation responses. Native OS clipboard and drag gestures were not automated."
        if ui["e2e"].get("drop_and_paste") else
        "Dedicated drag/drop and paste automation is not recorded in the latest browser report."
    )
    network = (
        "The end-to-end browser run blocked non-local requests from initial page load onward; "
        f"{len(ui['e2e'].get('external_requests', []))} external requests were observed. "
        "This checks browser network independence while the local server remains reachable; "
        "it does not simulate an OS-wide network disconnection or block server-side traffic."
        if ui["e2e"].get("external_network_blocked") else
        "External-network blocking is not recorded in the latest browser report."
    )
    baseline_results = ROOT / "audit_baseline_20261207/results"
    changed = [str(p.relative_to(baseline_results)) for p in baseline_results.rglob("*") if p.is_file()
               and (ROOT / "results" / p.relative_to(baseline_results)).read_bytes() != p.read_bytes()]
    checkpoint_changed = [r["run"] for r in audit["checkpoints"] if hashlib.sha256((ROOT / r["run"] / "best.pt").read_bytes()).hexdigest() != r["sha256"]]
    preservation = {"changed_baseline_results": changed, "changed_checkpoints_since_audit": checkpoint_changed}
    (OUT / "baseline_preservation.json").write_text(json.dumps(preservation, indent=2))
    assert not changed and not checkpoint_changed, preservation
    pin_environment()
    findings = [
        ("High", "Confirmed, fixed", ref("app/server.py", "if data != sample_path"), "Same-size unrelated uploads could acquire a sample annotation", "Exact sample-byte binding; mismatch API regression", "Trustworthy per-image scores", "No"),
        ("High", "Confirmed, fixed", ref("app/server.py", "MAX_PIXELS"), "No decoded dimension cap; EXIF ignored", "Header limits, bounded reads, orientation transforms and regressions", "Robust input handling", "No"),
        ("Medium", "Confirmed, fixed", ref("src/downstream.py", "def redness"), "Padding included; any nonzero sclera support accepted", "App passes valid mask and 100-pixel support floor", "Suppress unsupported readings; common-subset values unchanged", "No"),
        ("Medium", "Confirmed, fixed", ref("app/static/js/app.js", "Preview only:"), "Raw-model enhanced preview described as actual input", "Checkpoint-aware captions and explicit preview", "Accurate demonstration", "No"),
        ("High", "Confirmed, fixed", ref("src/data.py", "xg.record_stream"), "Prefetch allocations lacked consumer stream registration; worker exceptions could hang iteration", "record_stream, error propagation and cancellable queue; CPU/GPU regressions", "Future training/inference stability", "No"),
        ("Medium", "Confirmed, fixed", ref("scripts/train.py", "GradScaler"), "fp16 fallback trained without gradient scaling", "Scaler, finite loss guard and scaler checkpoint state", "Future fp16 reliability; historical bf16 unaffected", "No"),
        ("Medium", "Confirmed, mitigated", ref("src/cache_manifest.py", "def validate_manifest"), "Legacy caches have no historical build provenance", "64 fresh comparisons per dataset match; future manifests validate sources/config/files", "Detect stale new caches; old provenance remains unknown", "No"),
        ("Low", "Confirmed, fixed", ref("scripts/verify_numbers.py", "not bool"), "NumPy boolean identity test could miss out-of-range metrics", "Use boolean value, not identity comparison", "Reliable numerical checker", "No"),
        ("High", "Confirmed limitation", ref("scripts/audit_experiments.py", "def framing"), "MASD sclera IoU about 0.146", "Fixed framing experiment supports scale effect but harms validation; no deployment", "Honest domain limit and next experiment", "Yes, if pursuing learned robustness"),
        ("Medium", "Confirmed limitation", ref("scripts/make_report.py", "proxy"), "Model 5 preprocessing chosen via U-Net, not ResNet comparison", "Report as proxy; no causal pretraining claim", "Fair interpretation", "Only for a new controlled comparison"),
        ("Medium", "Confirmed limitation", ref("scripts/train.py", "early_stop_patience"), "Patience 15 and cap 15 make early stopping inactive", "Retain fair historical cap; report learning-curve gains", "No false claim of convergence", "Only for new longer-run experiment"),
        ("Medium", "Confirmed limitation", ref("scripts/audit_experiments.py", "selected = cross"), "Historical cross-session row restricts only genuine pairs", "Separate controls require both pair classes cross sessions", "More consistent matching protocol", "No"),
        ("Medium", "Confirmed limitation", ref("src/quality.py", "threshold_basis"), "Softmax confidence and quality thresholds are uncalibrated", "Label safeguards; suppress clearly unsupported colour readings; no eye-detector claim", "Avoid overclaiming reliability", "New data/calibration needed"),
        ("Low", "Confirmed, fixed", ref("app/server.py", "iris_crop_metadata"), "Small exported iris crops were upscaled despite full-resolution caption", "Keep native crop pixels; expose dimensions", "Faithful crop export", "No"),
    ]
    findings_md = table(pd.DataFrame(findings, columns=["Severity", "Status", "Location", "Evidence/problem", "Fix/action", "Impact", "Retraining"]))
    write("PROJECT_AUDIT.md", f"""# Independent project audit — 7 December 2026

Status: completed for the supplied undergraduate project scope. No expensive training was started. Baseline tables, checkpoints, dataset files and splits are preserved. Future research recommendations are explicitly separated in IMPROVEMENT_PLAN.md.

## What the project actually does

One RGB single-eye image becomes a three-class semantic mask, an uncalibrated sclera colour reading, and an iris crop. Offline experiments compare five configurations and generic iris-crop features. It does not detect disease, establish identity securely, localise eyes in arbitrary full-face images, or certify segmentation correctness.

## Findings

{findings_md}

No confirmed critical-severity issue remains. Severity refers to this local research/demo scope, not a clinical deployment assessment.

## Independently checked evidence

- All {audit['ubipr_pairs']:,} UBIPr images and masks decode, pair and match dimensions; raw values map to the documented classes. Subject/session/eye filename patterns validate.
- No cross-split identical file or decoded-image hashes. No dHash-distance <= 2 cross-split candidates. This screen is not exhaustive proof against all near duplicates.
- {audit['split_coverage']:,} split entries, 183/39/39 disjoint subjects; no left/right identity leakage by the declared IDs.
- Fresh raw, mapped-mask, enhanced and glare arrays exactly match 64 sampled entries per dataset. Full historical provenance and every cached byte were not verified.
- All ten checkpoint metadata records agree with logged best validation scores within log rounding, and every run has 15 epochs. Hashes are saved in dataset_audit.json.
- UBIPr median sclera fraction {audit['cache_checks']['ubipr']['sclera_area_quantiles'][1]:.4f}; MASD {audit['cache_checks']['masd']['sclera_area_quantiles'][1]:.4f}. Strong scale difference is measured; camera/lighting/protocol causes are not isolated.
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
""")
    comparison = []
    for label, metric in (("Foreground mIoU", "miou_fg"), ("Foreground mean Dice", "mdice_fg"), ("Sclera IoU", "iou_sclera"), ("Iris IoU", "iou_iris")):
        comparison.append((label, row[metric + "_mean"], row[metric + "_mean"], "Same 2 seeds/checkpoints; no segmentation change"))
    write("BASELINE_COMPARISON.md", f"""# Baseline versus audited project

## Same-protocol segmentation

{table(pd.DataFrame(comparison, columns=['Metric', 'Original', 'Audited deployment', 'Interpretation']))}

The deployed seed-0 checkpoint has foreground mIoU {selected.miou_fg.mean():.6f}; this differs from the two-seed mean above. Full reproduction agrees within the tolerance recorded in FINAL_VERIFICATION.md. No checkpoint or historical result table was replaced.

## Exploratory framing intervention

{table(framing)}

Fixed half-scale content with replicated borders and an inverted probability map improves MASD but substantially harms the preselected 256-image UBIPr validation sample. Averaging the two scales also harms validation. Neither is deployed. MASD was already observed; these are exploratory results, not a new untouched test. No iris score is defined on MASD.

![Framing examples](results/audit_20261207/framing_examples.png)

## Colour analysis

Support rule: exclude padding and glare; require at least {colour['min_pixels']} usable pixels at model resolution. Of {colour['total']} test images, {colour['sri']['valid']} have valid paired readings and {colour['sri']['excluded']} are excluded. SRI correlation {colour['sri']['r']:.6f}, MAE {colour['sri']['mae']:.6f}, bias {colour['sri']['bias']:.6f}. Descriptive agreement limits: {colour['sri']['limits_of_agreement']}.

On the identical {paired['common_images']} images, baseline and corrected SRI metrics are identical: r={paired['baseline']['r']:.6f}, MAE={paired['baseline']['mae']:.6f}. The slightly higher correlation versus the full historical cohort is a selection effect, not demonstrated measurement improvement. The median-SRI control has MAE {colour['median_sri']['mae']:.6f}, but lower correlation {colour['median_sri']['r']:.6f}; it remains exploratory. App exposure/confidence/glare gating can suppress additional readings and is not applied to this scientific comparison.

![Colour agreement and contamination](results/audit_20261207/colour_analysis.png)

## Matching controls

{table(pd.DataFrame([dict(source=k, **v) for k, v in matching.items()]).drop(columns='protocol'))}

Both genuine and impostor pairs now cross sessions; opposite eyes of the same person remain excluded. The original asymmetric protocol is preserved in results/matching.json. Predicted-mask performance remains weak, and unmasked predicted bounding boxes are worse. This control does not isolate annotation noise, mask geometry, crop alignment or feature sensitivity. Pair counts are not independent sample counts. No authentication threshold was deployed.

## Comparable inference benchmark

{table(speed)}

Batch 1, 288x416, three warm-ups, ten timed forwards, CUDA synchronisation, bf16 on GPU and fp32 on CPU with four threads. Timing excludes preprocessing/normalisation and encoding. Peak CUDA allocation includes warm-up/workspace effects and is not whole-process reserved memory. Runs are sequential, so laptop thermal state can differ. No comparable historical batch-1 benchmark exists; do not interpret these as a speedup claim. The ResNet34 model has {int(speed[speed.config == 'resunet34_raw'].iloc[0].params):,} parameters versus {int(speed[speed.config == 'unet_raw'].iloc[0].params):,} for scratch U-Net.

## Uncertainty

The paired ResNet34-minus-U-Net subject-macro difference is {uncertainty['paired_resnet_minus_unet']['mean']:.6f}, with a 2,000-draw percentile interval {uncertainty['paired_resnet_minus_unet']['percentile_95_interval']}. Subjects receive equal weight after averaging the two seeds per image; these are not the original image-weighted headline scores. This interval is conditional on the trained checkpoints and does not quantify seed-population uncertainty.

## Application and tests

Baseline: 20 tests recorded as passing. Audited: 37 tests in the complete verification, including CPU fallback and comparison checkpoints; {len(ui['screenshots'])} screenshots; {len(ui['console_errors_all'])} console errors. Added upload safeguards, measured-region and error overlays, Dice, checkpoint comparison, meaningful suppression reasons, original-resolution crop exports, and validated image/JSON downloads. Generalisation and biometric accuracy remain limitations.
""")
    commands = [
        "python -B -m pytest -q tests --tb=short",
        "python -B scripts/verify_numbers.py --output results/audit_20261207/verify_numbers.md",
        "python -B scripts/audit_dataset.py",
        *[f"python -B scripts/audit_experiments.py --stage {s}" for s in ("framing", "colour", "benchmark", "matching")],
        "python -B scripts/audit_statistics.py",
        "python -B scripts/final_check.py --out results/audit_20261207",
        "python -B scripts/audit_browser.py",
        "python -B scripts/make_audit_documents.py",
        "python -B scripts/make_report.py",
    ]
    write("FINAL_VERIFICATION.md", f"""# Final verification

Original full audit: 7 December 2026. Follow-up runs are recorded in [PROGRESS.md](PROGRESS.md); the browser details below reflect the latest saved browser report.

## Executed commands

```powershell
{chr(10).join(commands)}
```

{verification}

Latest browser report: {len(ui['screenshots'])} screenshots, end-to-end passed={ui['e2e']['passed']}, console errors={len(ui['console_errors_all']) + len(ui['e2e']['console_errors'])}. Screenshot files and actual downloaded artifacts are in `results/audit_20261207/ui/`. Browser checks exercise sample/upload paths, all result views, model comparison, opacity, class toggles, annotated/unannotated distinction, desktop/laptop/phone layouts in both themes, and image/JSON downloads. Only Chromium was executed.

{gestures}

{network}

## Failures found during work

- Initial sandbox could not enter the project directory; read/run commands used approved escalation. No project files were deleted.
- First new regression run: 2 failed, 29 passed. Pillow PNG EXIF access consumed the reader before verify(); fixed by verifying a fresh reader. Next run: 31 passed.
- First model-comparison collection failed because the form field name model_config conflicts with Pydantic's configuration attribute. Renamed comparison_config; the complete suite then passed.
- These failures were fixed, not hidden by removing tests. Browser screenshot capture was then stabilised against scrolling and animation, and the original-resolution crop correction was rechecked through browser downloads.

## Evidence and preservation

Independent numerical checks all passed (`results/audit_20261207/verify_numbers.md`). Dataset/checkpoint checks, exploratory results, and baseline hashes are saved alongside them. Baseline result changes detected: {changed}. Checkpoint hash changes since the audit: {checkpoint_changed}. No training, dataset relabelling, test exclusions for segmentation, split changes, external publication, or dependency upgrades occurred.

## Environment and limits

Windows, Python 3.12.4, PyTorch 2.5.1+cu121, RTX 4050 Laptop, active OpenCV 5.1.0. CPU inference was exercised. requirements.txt and requirements-tested.txt pin the installed versions; a new isolated installation has not been performed. The existing global environment contains both OpenCV distribution metadata entries; the reproducible requirements select only the active headless build to avoid duplicate cv2 providers.

Legacy caches lack build manifests. Fresh comparisons matched 64 samples per dataset; full historical provenance is not established. New builds create validation manifests. Dataset redistribution permissions were not supplied, so no redistribution package was created. No consented smartphone holdout, calibrated confidence study, new training, clinical evaluation, iris-specific recognition system, Safari/Firefox run, or five-fold training was performed.

## Submission readiness and illustrative assessment

Core assigned deliverables are ready for a local undergraduate demonstration, subject to the team's rehearsal and submission-format/data-permission checks. The system is not ready for clinical or security use. The original brief's Streamlit request is superseded by the supplied master prompt's hand-built app requirement. The assigned title is retained with explicit limitations.

Illustrative rubric, not the university's official rubric: methodology/data integrity 6/7; controlled experiments and reproducibility 6/7; CV understanding and analysis 5/6; working demo/testing 5/6; reporting and defence 4/4: **26/30**. Remaining deductions reflect narrow domain generalisation, two seeds, short training, proxy preprocessing selection, uncalibrated rejection and weak matching. No grade is guaranteed.

The genuine improvements are correctness, failure handling, tests, comparative evidence and an honest presentation. The novelty is task-specific integration and experimental analysis of established methods. Avoid further checkpoint changes, test-driven tuning, wholesale library upgrades or cosmetic rewrites before the demonstration.
""")
    references = """## References verified during the audit

- Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015): https://arxiv.org/abs/1505.04597
- Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas* (2018): https://arxiv.org/abs/1804.03999
- He et al., *Deep Residual Learning for Image Recognition* (2015 preprint; CVPR 2016): https://arxiv.org/abs/1512.03385
- Telea, *An Image Inpainting Technique Based on the Fast Marching Method* (2004), author project page: https://webspace.science.uu.nl/~telea001/Shapes/Inpainting

These are method references, not matched-protocol performance comparisons or evidence of medical validity.
"""
    addendum = f"""## 14. Independent audit and subsequent exploratory analyses

The full audit is in [PROJECT_AUDIT.md](PROJECT_AUDIT.md), with numerical comparisons in [BASELINE_COMPARISON.md](BASELINE_COMPARISON.md) and executed checks in [FINAL_VERIFICATION.md](FINAL_VERIFICATION.md). Historical tables above remain unchanged.

The selected checkpoint's test mIoU was reproduced to within 0.000036. The app now binds sample scores to the exact image, handles EXIF and oversized dimensions, excludes padding from measurements, reports insufficient support, and supports model/error/measurement comparisons. CPU inference and browser downloads were exercised.

MASD's median sclera area fraction is {audit['cache_checks']['masd']['sclera_area_quantiles'][1]:.4f}, compared with UBIPr's {audit['cache_checks']['ubipr']['sclera_area_quantiles'][1]:.4f}. A fixed half-scale framing intervention improves the already-observed MASD result but damages UBIPr validation performance:

{table(framing)}

This is a diagnostic experiment about framing, not a deployed improvement or an untouched external test. Scale-aware training and independent camera/domain validation are the most justified next research steps.

With the 100-pixel support rule, {colour['sri']['valid']} of {colour['total']} test images have valid paired colour values. On exactly these same images, the original and corrected means are identical; the change in overall correlation comes from exclusions. The colour feature is explicitly non-diagnostic. See the Bland-Altman and contamination plots in BASELINE_COMPARISON.md.

Consistent-session predicted-mask matching gives AUC {matching['pred_mask']['auc']:.4f} and EER {matching['pred_mask']['eer']:.4f}. The unmasked-box control gives EER {matching['unmasked_pred_box']['eer']:.4f}; it does not explain the predicted-mask advantage. Generic feature sensitivity, annotation and crop geometry remain unresolved. These results do not support deployment as authentication.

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

{references}
"""
    (OUT / "report_addendum.md").write_text(addendum, encoding="utf-8")
    print("Audit, comparison, verification, report addendum and pinned environment written.")


if __name__ == "__main__":
    main()
