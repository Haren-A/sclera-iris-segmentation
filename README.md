# 👁️ Sclera and Iris Segmentation

Deep learning that finds the **sclera** (white of the eye) and the **iris** (coloured ring) in a photo of one eye,
with a local web app to try it. University Computer Vision project by a team of two (Team 37).

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

## ✨ What it does

- 🎯 Labels every pixel as background, sclera or iris
- 🔬 Compares five model setups on people kept separate between training and testing
- 🌡️ Shows an experimental sclera redness reading (not a medical diagnosis)
- 🖥️ Web app: drag and drop an eye photo, see the mask and overlay, download results

## 📊 Results (UBIPr test set, mean of 2 seeds, no post-processing)

| Model | Mean IoU (sclera and iris) |
|---|---|
| U-Net | 0.792 |
| U-Net + glare removal and CLAHE | 0.791 |
| Attention U-Net | 0.793 |
| Attention U-Net + glare removal and CLAHE | 0.791 |
| 🏆 U-Net with ResNet34 encoder | **0.800** |

![Comparison of the five models](figures/ablation_bars.png)

## ⚠️ Limitations

- Close-up photos from a different dataset (MASD) are much harder: the original model's sclera IoU was 0.146.
  A [follow-up experiment](results/robustness_20261208/report.md) improved close-up framing, but it is still unreliable there.
- It does not diagnose disease and is not a secure identity check.

More detail: [full report](REPORT.md) · [design decisions](DECISIONS.md)

## 🚀 Run the web app

```
run_app.bat            # Windows: close-up model (experimental)
python app/server.py   # original baseline model
```

It opens http://127.0.0.1:8000 and works offline. It needs the trained model files, which are not included in this repository.

## 🛠️ Setup

1. Tested: Windows, Python 3.12.4 and an NVIDIA RTX 4050 Laptop GPU. CPU fallback is supported for the app.
2. CUDA build of PyTorch (this project used 2.5.1 + cu121):
   `pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121`
3. `pip install -r requirements.txt` and, for the UI tests, `python -m playwright install chromium`.
   Dependencies are pinned to the tested installation; `requirements-tested.txt` also records transitive versions.
   A fresh isolated installation has not yet been validated. Use only `opencv-python-headless`, avoiding duplicate OpenCV packages.
4. Data in the project folder: `ubipr1/single_eye/*.jpg|*.png` (UBIPr) and `MASD/Images|Masks/<id>/` (MASD).

Large caches (~11 GB) go to `~/cv_pro_cache` (outside the OneDrive-synced folder); override with `CVPRO_CACHE`.

Do not redistribute the datasets or private photographs without permission.

## 🔁 Pipeline, one command per stage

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

## 📁 Folder map

```
cv_pro/
  README.md REPORT.md DECISIONS.md run_app.bat requirements.txt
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
