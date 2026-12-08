# Sclera and Iris Segmentation (Team 37)

Deep-learning segmentation of **sclera** and **iris** in single-eye photos (UBIPr), with a 5-model ablation, a
proof-of-concept sclera redness indicator, iris crops with a small matching experiment, and a hand-built web app.
Results and discussion: [`REPORT.md`](REPORT.md). Every decision and deviation: [`DECISIONS.md`](DECISIONS.md).
Phase log: [`PROGRESS.md`](PROGRESS.md).

## Start the web app

```
run_app.bat                  # Windows: updated close-up model (experimental)
python app/server.py          # original published baseline
```

The batch launcher loads `runs/robustness_20261208/mixed/seed0/best.pt`, the validation-selected close-up candidate.
The app labels it experimental and keeps the published baseline tables separate. Close any existing app server
window before relaunching so port 8000 is available. The launcher starts the current source files on every run.

Direct Python startup loads the original baseline (`results/best_model.json`) unless `CVPRO_CKPT` is set. Both use
the GPU (CPU fallback if no GPU), print
the URL (http://127.0.0.1:8000) and opens the browser. Works offline (no CDN, system fonts, inline SVG icons).
Options: `--port 8000`, `--no-browser`; `CVPRO_CKPT=path/to/best.pt` to load another checkpoint.

Pages: **Segment** (drag & drop / click / paste, test-set samples with ground truth, views Original · Preprocessed ·
Glare · Mask · Overlay · Compare · Ground truth, opacity and class toggles, regions + confidence, redness gauge,
iris crop, downloads), **Model & results** (all values read from `results/`), **About**.

## Setup

1. Tested: Windows, Python 3.12.4 and an NVIDIA RTX 4050 Laptop GPU. CPU fallback is supported for the app.
2. CUDA build of PyTorch (this project used 2.5.1 + cu121):
   `pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121`
3. `pip install -r requirements.txt` and, for the UI tests, `python -m playwright install chromium`.
   Dependencies are pinned to the tested installation; `requirements-tested.txt` also records transitive versions.
   A fresh isolated installation has not yet been validated. Use only `opencv-python-headless`, avoiding duplicate OpenCV packages.
4. Data in the project folder: `ubipr1/single_eye/*.jpg|*.png` (UBIPr) and `MASD/Images|Masks/<id>/` (MASD).

Large caches (~11 GB) go to `~/cv_pro_cache` (outside the OneDrive-synced folder); override with `CVPRO_CACHE`.

## Independent audit and submission materials (7 December 2026)

Start with [PROJECT_AUDIT.md](PROJECT_AUDIT.md), [BASELINE_COMPARISON.md](BASELINE_COMPARISON.md),
[FINAL_VERIFICATION.md](FINAL_VERIFICATION.md), [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md),
[VIVA_PREPARATION.md](VIVA_PREPARATION.md) and [DEMO_CHECKLIST.md](DEMO_CHECKLIST.md).
The original trained checkpoints and result tables are preserved. New experiments and screenshots are in
`results/audit_20261207/`; the earlier source/result backup is `audit_baseline_20261207/`.

The app now checks EXIF orientation, a 10 MB upload limit, 16 megapixels and 8192 pixels per side. It binds sample
ground truth to the exact sample file, exposes IoU/Dice and annotation-error views, and compares existing seed-0
checkpoints one at a time. Colour analysis excludes padding and glare and requires at least 100 usable model-resolution
sclera pixels. Warnings are conservative engineering checks, not a validated eye detector or calibrated correctness score.
The selected raw model uses original colours after resizing/normalisation; its enhanced view is a preview.
Iris exports retain the native crop resolution, including background/pupil masking.

MASD framing experiments are exploratory and are not deployed: the intervention that helps close-ups harms UBIPr
validation. Colour indices are non-diagnostic; generic iris matching remains a weak feasibility experiment.

A later user-upload failure prompted a separate, completed close-up training experiment. Results and visual review
are in [the robustness follow-up report](results/robustness_20261208/report.md). Both matched seeds passed the frozen
validation requirements. The selected candidate improved synthetic close-up test mIoU from 0.0637 to 0.8180,
with native test mIoU 0.8006 to 0.8014. It still misses substantial sclera on the saved failure photo, and 42.9% of
accepted MASD readings have sclera IoU below 0.5. This is a framing improvement, not reliable arbitrary-upload colour
measurement. Baseline results and the original selector are preserved. At the user's request, `run_app.bat` now
selects the improved candidate through a launcher-local override; direct Python startup still defaults to the baseline.

```powershell
python -B scripts/audit_dataset.py
python -B scripts/verify_numbers.py --output results/audit_20261207/verify_numbers.md
python -B scripts/audit_experiments.py --stage framing
python -B scripts/audit_experiments.py --stage colour
python -B scripts/audit_experiments.py --stage benchmark
python -B scripts/audit_experiments.py --stage matching
python -B scripts/audit_statistics.py
python -B scripts/final_check.py --out results/audit_20261207
python -B scripts/make_audit_documents.py
python -B scripts/make_report.py
```

These audit commands do not retrain or replace checkpoints. The matching control requires the existing local
ResNet50 weight file; it refuses to download missing weights. New cache builds include provenance manifests; legacy
caches warn and remain usable after the documented sample reconstruction checks. App startup needs the selected
checkpoint and local sample/data files, but no model-weight download. Train/evaluate/downstream stage commands below
write their standard outputs; use backups or separate run names when conducting new experiments.

Do not redistribute the datasets, private photographs or baseline backup without applicable permission.

## Pipeline, one command per stage

| Stage | Command | Output | Time on RTX 4050 Laptop |
|---|---|---|---|
| GPU check | `python scripts/gpu_check.py` | `results/gpu_check.txt` | seconds |
| Data audit | `python scripts/audit_data.py` | `results/data_audit.md`, `figures/audit_overlays.png` | ~4 min |
| Splits | `python scripts/make_splits.py` then `python scripts/split_stats.py` | `data/splits/*.txt`, `results/split_stats.md` | < 1 min |
| Cache data | `python scripts/prepare_data.py` | `~/cv_pro_cache/*.npy` | ~6 min |
| Glare check | `python scripts/glare_debug.py` | `figures/glare_debug.png`, `results/glare_check.txt` | ~1 min |
| Unit tests | `python -m pytest -q tests` | 12 core + 8 API tests | ~2 min |
| Verify numbers | `python scripts/verify_numbers.py` | `results/verify_numbers.md` (independent recomputation) | ~3 min |
| Final checks | `python scripts/final_check.py` | `results/final_check.md` (tests, reproduction, app, UI) | ~10 min |
| Progress bar | `python scripts/progress.py [--watch]` | terminal | seconds |
| Train one run | `python scripts/train.py --config configs/attunet_prep.yaml --seed 0` | `runs/attunet_prep/seed0/` | 15-25 min (15 epochs) |
| Train ablation | `python scripts/run_queue.py --seeds 0 1` (resumable, skips finished runs) | `runs/*/seed*/` | ~1.7 h per seed (10 runs ~3.5 h) |
| Evaluate (test once) | `python scripts/evaluate.py` | `results/ablation.csv/.md`, `postprocessing.md`, `best_model.json`, `masd_cross_dataset.md`, per-image CSVs | ~5 min |
| Figures | `python scripts/figures.py` | `figures/qualitative_grid.png`, `failures.png`, `training_curves.png`, `ablation_bars.png` | ~1 min |
| Downstream | `python scripts/downstream.py` | `results/redness*.md/csv`, `matching*.md/csv/json`, `figures/redness_scatter.png`, `iris_crops.png`, `matching_roc.png` | ~3 min |
| Summaries | `python scripts/summarize_results.py` | `results/gpu_speed.csv`, `*_summary.json` | seconds |
| Report | `python scripts/make_report.py` | `REPORT.md` | seconds |
| UI screenshots + E2E | start the app, then `python tests/ui_screenshots.py --url http://127.0.0.1:8000` | `figures/ui/*.png`, `figures/ui/ui_report.json` | ~3 min |

## Folder map

```
cv_pro/
  README.md REPORT.md DECISIONS.md PROGRESS.md run_app.bat requirements.txt
  configs/   one YAML per model + preprocessing (unet_raw, unet_prep, attunet_raw, attunet_prep, resunet34_raw, resunet34_prep)
  src/       utils (get_device, seeding), preprocess, data (RAM cache, GPU loader + augmentation), models, losses,
             metrics, postprocess, downstream
  scripts/   gpu_check, audit_data, make_splits, split_stats, prepare_data, glare_debug, train, run_queue, evaluate,
             figures, downstream, summarize_results, make_report
  data/splits/  subject-wise split files
  runs/      <config>/seed<k>/ best.pt, log.csv, train_log.txt, done.json, test_per_image*.csv, val_summary.json
  results/   all result files (tables, CSVs, JSON)
  figures/   all figures; figures/ui/ app screenshots
  app/       server.py (FastAPI) and static/ (index.html, css/, js/, icons/)
  tests/     test_core.py (loss, metrics, split leakage, augmentation, post-processing, models), test_api.py, ui_screenshots.py
```
